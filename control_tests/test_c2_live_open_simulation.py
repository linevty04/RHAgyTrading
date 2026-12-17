"""Cycle 2 Independent Adversarial Review & Wednesday Dec 2, 2026 09:35 ET Live-Open Dry-Run Simulation.

Strict read-only discipline on production files & databases:
- Takes SQLite Online Backup copies (`mode=ro` -> `.backup(...)`) of the REAL live databases
  (`control.db`, `discovery.db`, `trading_memory.db`, `sediment_ledger.db`) into `tmp_path`
  and copies REAL live `trading_control/config.json`, `trading_control/discovery_config.json`,
  and research candidate artifacts into isolated sandboxes.
- NEVER writes to live SQLite databases or live configs.
- Uses a realistic deterministic fake Robinhood MCP broker matching account `YOUR_RH_ACCOUNT_ID`
  (`equity=$3,096.37`, `cash=$3,096.37`, `buying_power=$3,096.37`, flat book, `option_level_2`,
  `limited_margin=True`) inheriting `Broker`'s real pagination & tri-state order-lookup logic.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.broker import Broker, BrokerError
from trading_control.execution import ExecutionService
from trading_control.ledger import Ledger
from trading_control.risk import RiskManager, check_discovery_veto_status
from trading_control.service import Controller
from trading_control.types import (
    OrderIntent,
    RiskDecision,
    compute_config_hash,
    compute_policy_authorization_digest,
    compute_policy_manifest,
    utcnow,
)
from scripts.qc_db_reconcile_and_audit import reconcile_control_registry_and_state

ACCOUNT_NUMBER = "YOUR_RH_ACCOUNT_ID"
WED_OPEN_UTC = dt.datetime(2026, 12, 2, 14, 35, 0, tzinfo=dt.timezone.utc)  # 2026-12-02 09:35:00 ET


def _sqlite_online_backup(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    """Take a consistent read-only SQLite Online Backup snapshot without touching the source DB."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=30.0)
    dst_conn = sqlite3.connect(dst, timeout=30.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst


def _build_realistic_mcp_schemas() -> Dict[str, Dict[str, Any]]:
    """Realistic Robinhood MCP tool schema dictionary matching account YOUR_RH_ACCOUNT_ID capabilities."""
    return {
        "get_accounts": {"inputSchema": {"properties": {}}},
        "get_portfolio": {"inputSchema": {"properties": {"account_number": {"type": "string"}}}},
        "get_equity_positions": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "cursor": {"type": "string"}}}},
        "get_option_positions": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "nonzero": {"type": "boolean"}, "cursor": {"type": "string"}}}},
        "get_equity_orders": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "state": {"type": "string"}, "cursor": {"type": "string"}}}},
        "get_option_orders": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "state": {"type": "string"}, "cursor": {"type": "string"}}}},
        "get_equity_order": {"inputSchema": {"properties": {"order_id": {"type": "string"}, "account_number": {"type": "string"}}, "required": ["order_id"]}},
        "get_option_order": {"inputSchema": {"properties": {"order_id": {"type": "string"}, "account_number": {"type": "string"}}, "required": ["order_id"]}},
        "get_advanced_orders": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "cursor": {"type": "string"}}}},
        "get_banking_transactions": {"inputSchema": {"properties": {"limit": {"type": "integer"}}}},
        "get_equity_quotes": {"inputSchema": {"properties": {"symbols": {"type": "array"}}}},
        "get_equity_price_book": {"inputSchema": {"properties": {"symbols": {"type": "array"}}}},
        "get_option_quotes": {"inputSchema": {"properties": {"instrument_ids": {"type": "array"}}}},
        "get_option_instruments": {"inputSchema": {"properties": {"ids": {"type": "string"}}}},
        "review_equity_order": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "symbol": {"type": "string"}, "side": {"type": "string"}, "type": {"type": "string"}, "quantity": {"type": "string"}, "limit_price": {"type": "string"}, "time_in_force": {"type": "string"}, "market_hours": {"type": "string"}}}},
        "place_equity_order": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "symbol": {"type": "string"}, "side": {"type": "string"}, "type": {"type": "string"}, "quantity": {"type": "string"}, "limit_price": {"type": "string"}, "time_in_force": {"type": "string"}, "market_hours": {"type": "string"}, "ref_id": {"type": "string"}}}},
        "review_option_order": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "type": {"type": "string"}, "quantity": {"type": "string"}, "price": {"type": "string"}, "direction": {"type": "string"}, "time_in_force": {"type": "string"}, "legs": {"type": "array"}}}},
        "place_option_order": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "type": {"type": "string"}, "quantity": {"type": "string"}, "price": {"type": "string"}, "direction": {"type": "string"}, "time_in_force": {"type": "string"}, "legs": {"type": "array"}, "ref_id": {"type": "string"}}}},
        "cancel_equity_order": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "order_id": {"type": "string"}}}},
        "cancel_option_order": {"inputSchema": {"properties": {"account_number": {"type": "string"}, "order_id": {"type": "string"}}}},
    }


class DeterministicRobinhoodMCPBroker(Broker):
    """Deterministic fake Robinhood MCP broker inheriting real `Broker` pagination & order-lookup logic."""

    def __init__(
        self,
        *,
        account_number: str = ACCOUNT_NUMBER,
        equity: float = 3096.37,
        cash: float = 3096.37,
        buying_power: float = 3096.37,
        equity_positions: Optional[List[Dict[str, Any]]] = None,
        option_positions: Optional[List[Dict[str, Any]]] = None,
        equity_orders: Optional[List[Dict[str, Any]]] = None,
        option_orders: Optional[List[Dict[str, Any]]] = None,
        equity_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        option_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        option_instruments: Optional[Dict[str, Dict[str, Any]]] = None,
        order_lookup_handler: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ):
        self.schemas = _build_realistic_mcp_schemas()
        self.allow_writes = True
        self.rate = 3.0
        self.account_number = account_number
        self.equity = float(equity)
        self.cash = float(cash)
        self.buying_power = float(buying_power)
        self.equity_positions = list(equity_positions or [])
        self.option_positions = list(option_positions or [])
        self.equity_orders = list(equity_orders or [])
        self.option_orders = list(option_orders or [])
        self.equity_quotes = dict(equity_quotes or {})
        self.option_quotes = dict(option_quotes or {})
        self.option_instruments = dict(option_instruments or {})
        self.order_lookup_handler = order_lookup_handler
        self.placed_orders: List[Dict[str, Any]] = []
        self.call_log: List[tuple] = []
        self._order_seq = 0

    def initialize(self):
        return self.schemas

    def call(self, name, arguments=None):
        args = dict(arguments or {})
        self.call_log.append((name, args))
        now_iso = utcnow()

        if name == "get_accounts":
            return {
                "accounts": [
                    {
                        "account_number": self.account_number,
                        "rhs_account_number": self.account_number,
                        "type": "limited_margin",
                        "brokerage_account_type": "individual",
                        "agentic_allowed": True,
                        "option_level": "option_level_2",
                        "state": "active",
                        "deactivated": False,
                        "permanently_deactivated": False,
                        "buying_power": f"{self.buying_power:.4f}",
                        "cash": f"{self.cash:.4f}",
                        "unsettled_funds": "0.0000",
                    }
                ]
            }

        if name == "get_portfolio":
            return {
                "account_number": self.account_number,
                "total_value": f"{self.equity:.4f}",
                "equity": f"{self.equity:.4f}",
                "extended_hours_equity": f"{self.equity:.4f}",
                "equity_value": f"{max(0.0, self.equity - self.cash):.4f}",
                "options_value": "0.0000",
                "market_value": f"{max(0.0, self.equity - self.cash):.4f}",
                "cash": f"{self.cash:.4f}",
                "buying_power": {"buying_power": f"{self.buying_power:.4f}"},
                "updated_at": now_iso,
            }

        if name == "get_equity_positions":
            return {"positions": list(self.equity_positions), "next_cursor": None}

        if name == "get_option_positions":
            return {"positions": list(self.option_positions), "next_cursor": None}

        if name == "get_equity_orders":
            return {"orders": list(self.equity_orders), "next_cursor": None}

        if name == "get_option_orders":
            return {"orders": list(self.option_orders), "next_cursor": None}

        if name == "get_advanced_orders":
            return {"advanced_orders": [], "next_cursor": None}

        if name == "get_banking_transactions":
            return {"results": []}

        if name in ("get_equity_order", "get_option_order"):
            if self.order_lookup_handler is not None:
                return self.order_lookup_handler(name, args)
            oid = str(args.get("order_id") or args.get("id") or "")
            pool = self.option_orders if name == "get_option_order" else self.equity_orders
            hit = next((o for o in pool if str(o.get("id") or "") == oid), None)
            if hit is not None:
                return {"order": dict(hit)}
            return {"orders": []}

        if name == "get_equity_quotes":
            syms = args.get("symbols") or []
            results = []
            for s in syms:
                su = str(s).upper()
                q = self.equity_quotes.get(su)
                if q is not None:
                    q_out = dict(q)
                    q_out.setdefault("symbol", su)
                    q_out.setdefault("state", "active")
                    q_out.setdefault("has_traded", True)
                    q_out.setdefault("venue_bid_time", now_iso)
                    q_out.setdefault("venue_ask_time", now_iso)
                    q_out.setdefault("venue_last_trade_time", now_iso)
                    q_out.setdefault("updated_at", now_iso)
                    results.append({"quote": q_out})
                else:
                    results.append(
                        {
                            "quote": {
                                "symbol": su,
                                "state": "active",
                                "has_traded": True,
                                "bid_price": "15.00",
                                "ask_price": "15.02",
                                "last_trade_price": "15.01",
                                "venue_bid_time": now_iso,
                                "venue_ask_time": now_iso,
                                "venue_last_trade_time": now_iso,
                                "updated_at": now_iso,
                            }
                        }
                    )
            return {"results": results}

        if name == "get_equity_price_book":
            return {"results": []}

        if name == "get_option_quotes":
            cids = args.get("instrument_ids") or []
            results = []
            for cid in cids:
                q = self.option_quotes.get(str(cid))
                if q is not None:
                    q_out = dict(q)
                    q_out.setdefault("instrument_id", str(cid))
                    q_out.setdefault("updated_at", now_iso)
                    results.append({"quote": q_out})
            return {"results": results}

        if name == "get_option_instruments":
            ids = [x.strip() for x in str(args.get("ids") or "").split(",") if x.strip()]
            return {"results": [self.option_instruments[i] for i in ids if i in self.option_instruments]}

        if name in ("review_equity_order", "review_option_order"):
            return {"order_checks": {}}

        if name in ("place_equity_order", "place_option_order"):
            self._order_seq += 1
            oid = f"sim-{name.split('_')[1]}-{self._order_seq:04d}"
            order_rec = {
                "id": oid,
                "ref_id": args.get("ref_id"),
                "account_number": self.account_number,
                "state": "confirmed",
                "created_at": now_iso,
                "updated_at": now_iso,
                "quantity": str(args.get("quantity") or "1"),
                "cumulative_quantity": "0",
                "price": args.get("price") or args.get("limit_price"),
                "symbol": args.get("symbol"),
                "side": args.get("side"),
                "direction": args.get("direction"),
                "legs": args.get("legs") or [],
            }
            self.placed_orders.append({"tool": name, "args": args, "order": order_rec})
            return {"order": order_rec}

        if name in ("cancel_equity_order", "cancel_option_order"):
            return {"order": {"id": args.get("order_id"), "state": "canceled"}}

        return {}


@pytest.fixture(scope="module")
def live_snapshot_master(tmp_path_factory) -> pathlib.Path:
    """Take ONE consistent read-only SQLite Online Backup of all 4 REAL live DBs + live configs."""
    master = tmp_path_factory.mktemp("c2_live_master")
    db_src = REPO_ROOT / "database"
    for db_name in ("control.db", "discovery.db", "trading_memory.db", "sediment_ledger.db"):
        src_p = db_src / db_name
        assert src_p.is_file(), f"Required live database missing: {src_p}"
        _sqlite_online_backup(src_p, master / "database" / db_name)

    (master / "trading_control").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "trading_control" / "config.json", master / "trading_control" / "config.json")
    shutil.copy2(
        REPO_ROOT / "trading_control" / "discovery_config.json",
        master / "trading_control" / "discovery_config.json",
    )

    # Copy research candidate artifacts referenced by live control.db:state['research_candidate']
    if (REPO_ROOT / "models" / "baseline_candidate.json").is_file():
        (master / "models").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            REPO_ROOT / "models" / "baseline_candidate.json",
            master / "models" / "baseline_candidate.json",
        )
    if (REPO_ROOT / "database" / "research").is_dir():
        (master / "database" / "research").mkdir(parents=True, exist_ok=True)
        for jf in (REPO_ROOT / "database" / "research").glob("*.json"):
            if jf.stat().st_size < 1_000_000:
                shutil.copy2(jf, master / "database" / "research" / jf.name)

    return master


def _make_sandbox(
    master: pathlib.Path,
    dst: pathlib.Path,
    *,
    include_discovery: bool = True,
    include_trading_memory: bool = True,
    corrupt_discovery: bool = False,
) -> pathlib.Path:
    """Build an isolated test workspace from the module-level Online Backup snapshot."""
    (dst / "database").mkdir(parents=True, exist_ok=True)
    (dst / "trading_control").mkdir(parents=True, exist_ok=True)
    (dst / "logs").mkdir(parents=True, exist_ok=True)

    shutil.copy2(master / "trading_control" / "config.json", dst / "trading_control" / "config.json")
    shutil.copy2(
        master / "trading_control" / "discovery_config.json",
        dst / "trading_control" / "discovery_config.json",
    )
    shutil.copy2(master / "database" / "control.db", dst / "database" / "control.db")
    shutil.copy2(master / "database" / "sediment_ledger.db", dst / "database" / "sediment_ledger.db")

    if include_trading_memory:
        shutil.copy2(master / "database" / "trading_memory.db", dst / "database" / "trading_memory.db")

    if corrupt_discovery:
        (dst / "database" / "discovery.db").write_bytes(b"NOT_A_VALID_SQLITE_DATABASE_HEADER_CORRUPT")
    elif include_discovery:
        # Read-only DB in Controller; hardlink within temp snapshot avoids duplicating 1.65 GB per test
        # while NEVER touching the production database under C:\Projects\Trading\database\discovery.db!
        os.link(master / "database" / "discovery.db", dst / "database" / "discovery.db")

    if (master / "models" / "baseline_candidate.json").is_file():
        (dst / "models").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            master / "models" / "baseline_candidate.json",
            dst / "models" / "baseline_candidate.json",
        )
    if (master / "database" / "research").is_dir():
        (dst / "database" / "research").mkdir(parents=True, exist_ok=True)
        for jf in (master / "database" / "research").glob("*.json"):
            shutil.copy2(jf, dst / "database" / "research" / jf.name)

    (dst / "logs" / "system_generation.json").write_text(
        json.dumps({"generation_id": "gen-wed-2026-12-02-open", "updated_at": utcnow()}),
        encoding="utf-8",
    )
    return dst


def _wed_market_session(*args, **kwargs):
    return {
        "session": "2026-12-02",
        "open": True,
        "regular_open": True,
        "extended": False,
        "market_hours": "regular_hours",
        "is_early_close": False,
        "is_weekend": False,
        "minutes_since_open": 5.0,
        "minutes_to_close": 385.0,
    }


def _build_live_option_intent(
    *,
    ref_id: str,
    now_dt: dt.datetime,
    symbol: str = "SOFI",
    option_id: str = "opt-sofi-20261218-15c",
    limit_price: float = 1.50,
    bid: float = 1.48,
    ask: float = 1.50,
    quantity: int = 1,
    model_version: str = "options_breakout_v1",
    strategy_id: str = "options_momentum_breakout",
    theme: str = "fintech_banking",
) -> OrderIntent:
    debit = round(limit_price * 100.0 * quantity, 2)
    return OrderIntent(
        ref_id=ref_id,
        account_number=ACCOUNT_NUMBER,
        asset="option",
        symbol=symbol,
        side="buy",
        quantity=quantity,
        limit_price=limit_price,
        effect="open",
        strategy_id=strategy_id,
        model_version=model_version,
        theme=theme,
        direction="debit",
        expected_net_profit=18.50,
        planned_loss=debit,
        maximum_loss=debit,
        generated_at=(now_dt - dt.timedelta(seconds=2)).isoformat(),
        expires_at=(now_dt + dt.timedelta(minutes=5)).isoformat(),
        legs=(
            {
                "option_id": option_id,
                "side": "buy",
                "position_effect": "open",
                "ratio_quantity": 1,
                "option_type": "call",
            },
        ),
        quote={
            "symbol": symbol,
            "instrument_id": option_id,
            "option_type": "call",
            "bid": bid,
            "ask": ask,
            "delta": 0.45,
            "gamma": 0.04,
            "theta": -0.02,
            "vega": 0.03,
            "iv": 0.42,
            "dte": 16,
            "spot": 15.00,
            "observed_at": now_dt.isoformat(),
            "received_at": now_dt.isoformat(),
            "source": "robinhood",
            "synthetic": False,
        },
    )


def _build_flat_live_account(now_dt: dt.datetime) -> Dict[str, Any]:
    return {
        "account_number": ACCOUNT_NUMBER,
        "equity": 3096.37,
        "cash": 3096.37,
        "buying_power": 3096.37,
        "equity_value": 0.0,
        "options_value": 0.0,
        "unsettled_funds": 0.0,
        "complete": True,
        "exposure_complete": True,
        "option_valuation_complete": True,
        "orders_pagination_complete": True,
        "positions_pagination_complete": True,
        "observed_at": now_dt.isoformat(),
        "option_level": "option_level_2",
        "account_type": "limited_margin",
        "limited_margin": True,
        "positions": {},
        "option_positions": {},
        "orders": [],
        "planned_risk": 0.0,
        "options_maximum_loss": 0.0,
        "option_exposure": {},
        "theme_exposure": {},
        "market_regime": "BULL",
        "options_centric_mode": True,
    }


# =============================================================================
# TEST 1: Live Cold-Start Reconciliation & Health Readiness at Wed 09:35 ET
# =============================================================================
def test_01_live_cold_start_reconciliation_and_health_readiness(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path, monkeypatch
):
    """Run `Controller.cycle()` on real live DB backups & configs at Wed Dec 2 09:35 ET."""
    sandbox = _make_sandbox(live_snapshot_master, tmp_path / "t01_cold_start")
    broker = DeterministicRobinhoodMCPBroker()

    # Keep screen_entries inert during cold-start health check so we verify pure reconciliation + readiness
    import trading_control.service as svc_mod

    monkeypatch.setattr(svc_mod, "market_session", _wed_market_session)

    ctrl = Controller(sandbox, broker=broker)
    monkeypatch.setattr(ctrl, "screen_entries", lambda account, session=None: [])
    # Disable live OS process scan in hermetic test so host Python processes never trigger unrelated halts
    ctrl.config["enable_legacy_writer_process_scan"] = False

    status = ctrl.cycle()

    assert status["status"] == "healthy", f"Unexpected cycle status: {status}"
    assert status["mode"] == "live"
    assert status["data_ready"] is True
    assert status["protection_ready"] is True
    assert status["entry_ready"] is True
    assert status["exposure_complete"] is True
    assert status["orders_pagination_complete"] is True
    assert status["positions_pagination_complete"] is True
    assert status["option_valuation_complete"] is True
    assert status["config_reload_failed"] is False
    assert status["halt"] is None
    assert status["generation_id"] == "gen-wed-2026-12-02-open"
    assert float(status["equity"]) == pytest.approx(3096.37, abs=0.01)
    assert float(status["buying_power"]) == pytest.approx(3096.37, abs=0.01)

    # Verify canonical Equity & Option FIFO accounting survived Controller.cycle() untouched
    pnl = ctrl.ledger.get("pnl_reconciliation")
    assert isinstance(pnl, dict)
    assert float(pnl["fifo_equity_realized_pnl"]) == pytest.approx(-369.75, abs=0.01)
    assert float(pnl["equity_execution_fifo_matched_pnl"]) == pytest.approx(-369.75, abs=0.01)
    assert float(pnl["equity_unresolved_opening_shares"]) == pytest.approx(132.344222, abs=1e-6)
    assert int(pnl["equity_unresolved_sell_orders"]) == 20
    assert int(pnl["equity_unresolved_sell_executions"]) == 22
    assert int(pnl["equity_unresolved_instruments"]) == 16
    assert pnl["equity_basis_complete"] is False
    assert float(pnl["options_realized_pnl"]) == pytest.approx(-1225.00, abs=0.01)
    assert int(pnl["unresolved_option_contracts"]) == 0


# =============================================================================
# TEST 2: Positive Live-Open Option & Equity Entry Gate-to-Submission Pass
# =============================================================================
def test_02_positive_live_open_option_and_equity_entry_pass(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Prove legitimate Wed 09:35 ET option & equity opens are ADMITTED & SUBMITTED without false positives."""
    sandbox = _make_sandbox(
        live_snapshot_master, tmp_path / "t02_positive_open", include_trading_memory=False
    )
    live_cfg = json.loads((sandbox / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    ledger = Ledger(sandbox / "database" / "control.db")

    # 1. Verify live options_breakout_v1 has manifest_version=2, valid authorization_digest, and exact hash match
    ob_rec = ledger.model("options_breakout_v1")
    assert ob_rec is not None and ob_rec["status"] == "production"
    rep = ob_rec["report"]
    expected_m = compute_policy_manifest(
        live_cfg,
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
    )
    assert rep["policy_manifest"]["manifest_version"] == 2
    assert rep["policy_hash"] == expected_m["policy_hash"]
    assert rep["decision_policy_hash"] == expected_m["decision_policy_hash"]
    assert rep["risk_policy_hash"] == expected_m["risk_policy_hash"]
    expected_digest = compute_policy_authorization_digest(
        version="options_breakout_v1",
        status="production",
        asset="option",
        strategy_id="options_momentum_breakout",
        policy_hash=expected_m["policy_hash"],
        decision_policy_hash=expected_m["decision_policy_hash"],
        risk_policy_hash=expected_m["risk_policy_hash"],
        authorized_at=rep["authorized_at"],
        authorization_reference=rep["authorization_reference"],
        authority=rep["authorization_source"],
    )
    assert rep["authorization_digest"] == expected_digest

    # 2. Verify live discovery.db at exact Wed 2026-12-02 09:35 ET is NOT erroneously flagged stale!
    veto_wed = check_discovery_veto_status(
        ledger.path,
        "SOFI",
        now=WED_OPEN_UTC,
        option_type="call",
        effect="open",
        require_store=True,
        max_store_age_seconds=live_cfg.get("discovery_veto_max_age_seconds"),
    )
    assert veto_wed["available"] is True
    assert veto_wed["current"] is True
    assert veto_wed["vetoed"] is False
    assert veto_wed["state"] == "ok"

    # 3. Positive Option Entry: RiskManager.evaluate + ExecutionService.submit -> ADMITTED & SUBMITTED!
    now_dt = dt.datetime.now(dt.timezone.utc)
    acct = _build_flat_live_account(now_dt)
    opt_cid = "opt-sofi-20261218-15c"
    opt_intent = _build_live_option_intent(
        ref_id="c2-wed-open-opt-001",
        now_dt=now_dt,
        symbol="SOFI",
        option_id=opt_cid,
        limit_price=1.50,
        bid=1.48,
        ask=1.50,
        quantity=1,
    )
    broker = DeterministicRobinhoodMCPBroker(
        option_quotes={
            opt_cid: {
                "instrument_id": opt_cid,
                "bid_price": "1.48",
                "ask_price": "1.50",
                "delta": "0.45",
                "gamma": "0.04",
                "theta": "-0.02",
                "vega": "0.03",
                "implied_volatility": "0.42",
                "updated_at": now_dt.isoformat(),
            }
        }
    )

    rm = RiskManager(live_cfg, ledger)
    dec_opt = rm.evaluate(opt_intent, acct, now=now_dt)
    assert dec_opt.allowed is True, f"Legitimate live option open falsely rejected: {dec_opt}"
    assert dec_opt.cash_reservation == pytest.approx(150.0, abs=0.01)
    assert dec_opt.risk_reservation == pytest.approx(150.0, abs=0.01)

    executor = ExecutionService(live_cfg, ledger, broker)
    sub_opt = executor.submit(
        opt_intent,
        acct,
        refresh_quote=lambda i, a: {
            **i.quote,
            "bid": 1.48,
            "ask": 1.50,
            "observed_at": utcnow(),
            "received_at": utcnow(),
        },
    )
    assert sub_opt["state"] == "confirmed", f"Option submission failed: {sub_opt}"
    assert sub_opt["order_id"].startswith("sim-option-")
    assert len(broker.placed_orders) == 1
    assert broker.placed_orders[0]["tool"] == "place_option_order"

    # Mark first option order terminal filled so we can test a legitimate live equity candidate next
    ledger.update_intent("c2-wed-open-opt-001", "filled", sub_opt["order_id"])

    # 4. Positive Equity Entry (within hard cash floor & intraday sniper sleeve cap)
    # Uses active live equity pilot `2d380548669ffa89` (631 walk-forward signals, positive mean return).
    eq_intent = OrderIntent(
        ref_id="c2-wed-open-eq-001",
        account_number=ACCOUNT_NUMBER,
        asset="equity",
        symbol="XLF",
        side="buy",
        quantity=2,
        limit_price=50.00,
        effect="open",
        strategy_id="high_score_equity_intraday",
        model_version="2d380548669ffa89",
        theme="traditional_banking",
        expected_net_profit=5.00,
        stop_price=48.00,
        planned_loss=4.00,
        generated_at=(now_dt - dt.timedelta(seconds=2)).isoformat(),
        expires_at=(now_dt + dt.timedelta(minutes=5)).isoformat(),
        quote={
            "symbol": "XLF",
            "bid": 49.99,
            "ask": 50.01,
            "observed_at": now_dt.isoformat(),
            "received_at": now_dt.isoformat(),
            "source": "robinhood",
            "synthetic": False,
        },
    )
    dec_eq = rm.evaluate(eq_intent, acct, now=now_dt)
    assert dec_eq.allowed is True, f"Legitimate live equity open falsely rejected: {dec_eq}"
    sub_eq = executor.submit(
        eq_intent,
        acct,
        refresh_quote=lambda i, a: {
            **i.quote,
            "bid": 49.99,
            "ask": 50.01,
            "observed_at": utcnow(),
            "received_at": utcnow(),
        },
    )
    assert sub_eq["state"] == "confirmed", f"Equity submission failed: {sub_eq}"
    assert len(broker.placed_orders) == 2
    assert broker.placed_orders[1]["tool"] == "place_equity_order"


# =============================================================================
# TEST 3: Adverse Gate Protection on Copied Live Snapshots
# =============================================================================
def test_03a_null_order_lookup_preserves_reservations_across_restart(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Finding #1: Null/malformed/mismatched/error single-order lookups preserve reservations across restart."""
    sandbox = _make_sandbox(
        live_snapshot_master, tmp_path / "t03a_null_lookup", include_trading_memory=False
    )
    ledger = Ledger(sandbox / "database" / "control.db")
    old_ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=360)).isoformat()
    intent = OrderIntent(
        ref_id="c2-null-lookup-ref",
        account_number=ACCOUNT_NUMBER,
        asset="equity",
        symbol="AAPL",
        side="buy",
        quantity=1,
        limit_price=120.0,
        effect="open",
        strategy_id="high_score_equity_intraday",
        model_version="5b1ac60a6f3a0db3",
        generated_at=old_ts,
        expires_at=old_ts,
    )
    ledger.reserve(intent, RiskDecision(True, "ok", 120.0, 20.0))
    ledger.update_intent(intent.ref_id, "unknown", broker_id="ord-uncertain-300s")
    with ledger.transaction() as c:
        c.execute("UPDATE intents SET created_at=?, updated_at=? WHERE ref_id=?", (old_ts, old_ts, intent.ref_id))

    adverse_replies = [
        lambda n, a: {"order": None},
        lambda n, a: {},
        lambda n, a: None,
        lambda n, a: {"order": {"id": "ord-WRONG-ID", "account_number": ACCOUNT_NUMBER}},
        lambda n, a: {"orders": [{"id": "ord-WRONG-LIST-ID", "account_number": ACCOUNT_NUMBER}]},
        lambda n, a: {"order": {"id": "ord-uncertain-300s", "account_number": "999999999"}},
        lambda n, a: (_ for _ in ()).throw(BrokerError("transport timeout")),
    ]
    # Direct Cycle 2 Defect #7 (Finding #1) check: non-empty list with only wrong ID -> 'unavailable' (mismatched_order_id)
    wrong_list_broker = DeterministicRobinhoodMCPBroker(
        order_lookup_handler=lambda n, a: {"orders": [{"id": "ord-WRONG-LIST-ID", "account_number": ACCOUNT_NUMBER}]}
    )
    wrong_list_res = wrong_list_broker.lookup_order_by_id("equity", "ord-uncertain-300s", account_number=ACCOUNT_NUMBER)
    assert wrong_list_res["status"] == "unavailable"
    assert wrong_list_res["reason"] == "mismatched_order_id"
    for reply_fn in adverse_replies:
        broker = DeterministicRobinhoodMCPBroker(order_lookup_handler=reply_fn)
        ctrl = Controller(sandbox, broker=broker)
        ctrl.config["enable_legacy_writer_process_scan"] = False
        ctrl.connect()
        ctrl.reconcile()
        row = ctrl.ledger.intent(intent.ref_id)
        assert row["state"] == "unknown", f"Reservation wrongly released on adverse reply: {row}"
        assert float(row["cash"]) == pytest.approx(120.0)
        assert float(row["risk"]) == pytest.approx(20.0)

    # Now confirm authoritative explicit absence (`{"orders": []}`) releases cleanly after >90s
    broker_absent = DeterministicRobinhoodMCPBroker(order_lookup_handler=lambda n, a: {"orders": []})
    ctrl_absent = Controller(sandbox, broker=broker_absent)
    ctrl_absent.config["enable_legacy_writer_process_scan"] = False
    ctrl_absent.connect()
    ctrl_absent.reconcile()
    row_after = ctrl_absent.ledger.intent(intent.ref_id)
    assert row_after["state"] == "rejected"
    assert float(row_after["cash"]) == 0.0
    assert float(row_after["risk"]) == 0.0


def test_03b_config_mutation_invalidates_manifest_and_repair_preserves_status(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Finding #2: Mutating risk/decision config invalidates options_breakout_v1 v2 hash; repair preserves status."""
    sandbox = _make_sandbox(
        live_snapshot_master, tmp_path / "t03b_manifest", include_trading_memory=False
    )
    live_cfg = json.loads((sandbox / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    ledger = Ledger(sandbox / "database" / "control.db")
    now_dt = dt.datetime.now(dt.timezone.utc)
    acct = _build_flat_live_account(now_dt)
    opt_intent = _build_live_option_intent(ref_id="c2-mut-opt-1", now_dt=now_dt)

    for key, new_val, expected_binding in (
        ("hard_cash_floor_usd", 0.0, "risk_policy_hash"),
        ("sniper_min_calibrated_ev_usd", 500.0, "decision_policy_hash"),
        ("hard_aggregate_risk_ceiling", 0.01, "risk_policy_hash"),
        ("themes", {**live_cfg["themes"], "SOFI": "mutated_theme_group"}, "risk_policy_hash"),
    ):
        mut_cfg = copy.deepcopy(live_cfg)
        mut_cfg[key] = new_val
        dec = RiskManager(mut_cfg, ledger).evaluate(opt_intent, acct, now=now_dt)
        assert dec.allowed is False, f"Config mutation {key}={new_val} was NOT blocked!"
        assert dec.binding_constraint in (expected_binding, "policy_manifest_hash")

    # Cycle 2 Defect #3 (Finding #2): forged empty `{}`-report production row MUST be rejected for BOTH options & equities!
    ledger.register_model("forged_empty_prod", "production", {})
    rm_live = RiskManager(live_cfg, ledger)
    forged_opt = _build_live_option_intent(ref_id="c2-forged-opt", now_dt=now_dt, model_version="forged_empty_prod")
    dec_forged_opt = rm_live.evaluate(forged_opt, acct, now=now_dt)
    assert dec_forged_opt.allowed is False
    assert dec_forged_opt.binding_constraint == "policy_manifest_missing"

    forged_eq = OrderIntent(
        ref_id="c2-forged-eq",
        account_number=ACCOUNT_NUMBER,
        asset="equity",
        symbol="XLF",
        side="buy",
        quantity=2,
        limit_price=50.0,
        effect="open",
        strategy_id="high_score_equity_intraday",
        model_version="forged_empty_prod",
        theme="traditional_banking",
        expected_net_profit=5.0,
        stop_price=48.0,
        planned_loss=4.0,
        generated_at=(now_dt - dt.timedelta(seconds=2)).isoformat(),
        expires_at=(now_dt + dt.timedelta(minutes=5)).isoformat(),
        quote={
            "symbol": "XLF",
            "bid": 49.99,
            "ask": 50.01,
            "observed_at": now_dt.isoformat(),
            "received_at": now_dt.isoformat(),
            "source": "robinhood",
            "synthetic": False,
        },
    )
    dec_forged_eq = rm_live.evaluate(forged_eq, acct, now=now_dt)
    assert dec_forged_eq.allowed is False
    assert dec_forged_eq.binding_constraint == "model_authorization"

    # Active live equity pilots (with measured forward evidence) MUST still pass cleanly
    for active_pilot in ("2d380548669ffa89", "90853fe7497b18cf"):
        legit_eq = OrderIntent(**{**forged_eq.to_dict(), "ref_id": f"c2-legit-{active_pilot}", "model_version": active_pilot})
        dec_legit = rm_live.evaluate(legit_eq, acct, now=now_dt)
        assert dec_legit.allowed is True, f"Active live equity pilot {active_pilot} wrongly rejected: {dec_legit}"

    # Verify reconcile_control_registry_and_state NEVER re-promotes shadow or revoked rows
    for forced_status in ("shadow", "revoked"):
        sub_r = _make_sandbox(
            live_snapshot_master,
            tmp_path / f"t03b_recon_{forced_status}",
            include_discovery=False,
            include_trading_memory=False,
        )
        l_r = Ledger(sub_r / "database" / "control.db")
        l_r.register_model("options_breakout_v1", forced_status, {})
        rep = reconcile_control_registry_and_state(sub_r, dry_run=False)
        after = l_r.model("options_breakout_v1")
        assert after["status"] == forced_status
        assert after["report"].get("operator_authorized") is not True
        assert rep["options_breakout_v1_updated"] is False


def test_03c_hard_cash_floor_blocks_both_options_and_equities_without_hints(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Finding #5 (Hard Cash Floor): $2,200 buy on $3,096.37 leaving $896.37 < $1,000 is rejected."""
    sandbox = _make_sandbox(
        live_snapshot_master, tmp_path / "t03c_hard_floor", include_trading_memory=False
    )
    live_cfg = json.loads((sandbox / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    ledger = Ledger(sandbox / "database" / "control.db")
    rm = RiskManager(live_cfg, ledger)
    now_dt = dt.datetime.now(dt.timezone.utc)

    # Omit upstream hints AND set artificially optimistic overrides to prove RiskManager recomputes from trusted config
    acct_optimistic = _build_flat_live_account(now_dt)
    acct_optimistic["options_centric_mode"] = False
    acct_optimistic["is_perfect_storm"] = True
    acct_optimistic["dynamic_continuation_padding_usd"] = 0.0
    acct_optimistic["dynamic_option_risk_fraction"] = 0.90
    acct_optimistic["dynamic_options_loss_fraction"] = 0.90
    acct_optimistic["dynamic_aggregate_risk_fraction"] = 0.90

    # Option $2,200 debit (1 contract @ $22.00) -> leaves $896.37 < $1,000 hard cash floor
    opt_2200 = _build_live_option_intent(
        ref_id="c2-hardfloor-opt", now_dt=now_dt, limit_price=22.00, bid=21.90, ask=22.00, quantity=1
    )
    dec_opt = rm.evaluate(opt_2200, acct_optimistic, now=now_dt)
    assert dec_opt.allowed is False
    assert dec_opt.binding_constraint == "hard_cash_floor"

    # Equity $2,200 buy (22 shares @ $100.00) -> leaves $896.37 < $1,000 hard cash floor
    eq_2200 = OrderIntent(
        ref_id="c2-hardfloor-eq",
        account_number=ACCOUNT_NUMBER,
        asset="equity",
        symbol="XLF",
        side="buy",
        quantity=22,
        limit_price=100.0,
        effect="open",
        strategy_id="momentum_baseline",
        model_version="2d380548669ffa89",
        theme="traditional_banking",
        expected_net_profit=50.0,
        stop_price=99.0,
        planned_loss=22.0,
        generated_at=(now_dt - dt.timedelta(seconds=2)).isoformat(),
        expires_at=(now_dt + dt.timedelta(minutes=5)).isoformat(),
        quote={
            "symbol": "XLF",
            "bid": 99.99,
            "ask": 100.01,
            "observed_at": now_dt.isoformat(),
            "received_at": now_dt.isoformat(),
            "source": "robinhood",
            "synthetic": False,
        },
    )
    dec_eq = rm.evaluate(eq_2200, acct_optimistic, now=now_dt)
    assert dec_eq.allowed is False
    assert dec_eq.binding_constraint == "hard_cash_floor"

    # Cycle 2 Defect #8 (Finding #5): Multi-leg Level-3 debit order with artificially low planned_loss ($100)
    # MUST enforce notional floor max(planned_loss, limit_price * 100 * qty) = $2,200 -> hard_cash_floor!
    acct_l3 = {**acct_optimistic, "option_level": "option_level_3"}
    mleg_2200 = OrderIntent(
        ref_id="c2-hardfloor-l3-mleg",
        account_number=ACCOUNT_NUMBER,
        asset="option",
        symbol="SOFI",
        side="buy",
        quantity=1,
        limit_price=22.00,
        effect="open",
        strategy_id="options_momentum_breakout",
        model_version="options_breakout_v1",
        theme="fintech_banking",
        direction="debit",
        expected_net_profit=50.0,
        planned_loss=100.0,
        maximum_loss=100.0,
        generated_at=(now_dt - dt.timedelta(seconds=2)).isoformat(),
        expires_at=(now_dt + dt.timedelta(minutes=5)).isoformat(),
        legs=(
            {"option_id": "opt-l3-1", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},
            {"option_id": "opt-l3-2", "side": "sell", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},
        ),
        quote={
            "symbol": "SOFI",
            "instrument_id": "opt-l3-1",
            "option_type": "call",
            "bid": 21.90,
            "ask": 22.00,
            "delta": 0.45,
            "gamma": 0.04,
            "theta": -0.02,
            "dte": 16,
            "spot": 15.0,
            "observed_at": now_dt.isoformat(),
            "received_at": now_dt.isoformat(),
            "source": "robinhood",
            "synthetic": False,
        },
    )
    dec_l3 = rm.evaluate(mleg_2200, acct_l3, now=now_dt)
    assert dec_l3.allowed is False
    assert dec_l3.binding_constraint == "hard_cash_floor"


def test_03d_missing_or_corrupt_discovery_blocks_opens_but_allows_closes(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Finding #5 (Discovery Veto): Missing/corrupt discovery.db blocks opens while permitting protective closes."""
    now_dt = dt.datetime.now(dt.timezone.utc)

    for mode_label, kwargs in (
        ("missing", {"include_discovery": False, "corrupt_discovery": False}),
        ("corrupt", {"include_discovery": False, "corrupt_discovery": True}),
    ):
        sandbox = _make_sandbox(
            live_snapshot_master,
            tmp_path / f"t03d_disc_{mode_label}",
            include_trading_memory=False,
            **kwargs,
        )
        live_cfg = json.loads((sandbox / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        ledger = Ledger(sandbox / "database" / "control.db")
        rm = RiskManager(live_cfg, ledger)

        acct = _build_flat_live_account(now_dt)
        opt_cid = "opt-sofi-held-1"
        acct["option_positions"] = {
            opt_cid: {
                "symbol": "SOFI",
                "side": "long",
                "quantity": 1,
                "uncommitted_quantity": 1,
                "average_price": 1.50,
            }
        }
        acct["positions"] = {"XLF": {"quantity": 5.0, "sellable": 5.0, "market_value": 250.0}}

        # Open MUST fail closed with discovery_veto_unavailable
        opt_open = _build_live_option_intent(ref_id=f"c2-disc-open-{mode_label}", now_dt=now_dt)
        dec_open = rm.evaluate(opt_open, acct, now=now_dt)
        assert dec_open.allowed is False
        assert dec_open.binding_constraint == "discovery_veto_unavailable"

        # Protective option close MUST STILL SUCCEED!
        opt_close = OrderIntent(
            ref_id=f"c2-disc-close-opt-{mode_label}",
            account_number=ACCOUNT_NUMBER,
            asset="option",
            symbol="SOFI",
            side="sell",
            quantity=1,
            limit_price=1.40,
            effect="close",
            strategy_id="protection",
            direction="credit",
            legs=({"option_id": opt_cid, "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
            quote={
                "symbol": "SOFI",
                "instrument_id": opt_cid,
                "option_type": "call",
                "bid": 1.40,
                "ask": 1.44,
                "observed_at": now_dt.isoformat(),
                "received_at": now_dt.isoformat(),
                "source": "robinhood",
                "synthetic": False,
            },
        )
        dec_opt_close = rm.evaluate(opt_close, acct, now=now_dt)
        assert dec_opt_close.allowed is True, f"Protective option close wrongly blocked on {mode_label} discovery.db: {dec_opt_close}"

        # Protective equity close MUST STILL SUCCEED!
        eq_close = OrderIntent(
            ref_id=f"c2-disc-close-eq-{mode_label}",
            account_number=ACCOUNT_NUMBER,
            asset="equity",
            symbol="XLF",
            side="sell",
            quantity=5,
            limit_price=49.90,
            effect="close",
            strategy_id="protection",
            quote={
                "symbol": "XLF",
                "bid": 49.90,
                "ask": 49.95,
                "observed_at": now_dt.isoformat(),
                "received_at": now_dt.isoformat(),
                "source": "robinhood",
                "synthetic": False,
            },
        )
        dec_eq_close = rm.evaluate(eq_close, acct, now=now_dt)
        assert dec_eq_close.allowed is True, f"Protective equity close wrongly blocked on {mode_label} discovery.db: {dec_eq_close}"


def test_03e_corrupt_config_reload_preserves_lkg_and_runs_protective_management(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path, monkeypatch
):
    """Finding #3: cash_floor_usd='oops' fails atomically, preserves LKG across all 4 views, and runs protection."""
    sandbox = _make_sandbox(
        live_snapshot_master, tmp_path / "t03e_bad_reload", include_trading_memory=False
    )
    now_iso = utcnow()
    # Seed an open equity position that breaches its stop-loss so we prove monitor_protection runs on next cycle
    broker = DeterministicRobinhoodMCPBroker(
        equity=3096.37,
        cash=2596.37,
        buying_power=2596.37,
        equity_positions=[
            {
                "symbol": "AAPL",
                "quantity": "5",
                "shares_available_for_sells": "5",
                "average_buy_price": "100.00",
                "created_at": (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=2)).isoformat(),
            }
        ],
        equity_quotes={
            "AAPL": {
                "symbol": "AAPL",
                "bid_price": "90.00",
                "ask_price": "90.04",
                "last_trade_price": "90.02",
                "updated_at": now_iso,
            }
        },
    )
    import trading_control.service as svc_mod

    monkeypatch.setattr(svc_mod, "market_session", _wed_market_session)

    ctrl = Controller(sandbox, broker=broker)
    ctrl.config["enable_legacy_writer_process_scan"] = False
    lkg_hash = ctrl.config_hash
    lkg_floor = ctrl.risk.greek_engine.cash_floor_usd
    assert lkg_floor == pytest.approx(1000.0)

    # Seed protective stop mark above current bid ($90.00 < stop $95.00)
    ctrl.ledger.set(
        "position_marks",
        {
            "AAPL": {
                "position_id": "pos-aapl-lkg-1",
                "stop": 95.00,
                "target": 120.00,
                "high": 100.00,
                "scaled_out": False,
            }
        },
    )

    # Track whether monitor_protection executes AND whether screen_entries is skipped
    protection_called = []
    entries_called = []
    orig_prot = ctrl.monitor_protection

    def _wrapped_prot(account):
        res = orig_prot(account)
        protection_called.append(res)
        return res

    monkeypatch.setattr(ctrl, "monitor_protection", _wrapped_prot)
    monkeypatch.setattr(ctrl, "screen_entries", lambda account, session=None: entries_called.append(True) or [])

    # Corrupt live config.json with semantic error cash_floor_usd="oops"
    cfg_path = sandbox / "trading_control" / "config.json"
    bad_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    bad_cfg["cash_floor_usd"] = "oops"
    cfg_path.write_text(json.dumps(bad_cfg, indent=2), encoding="utf-8")

    status = ctrl.cycle()

    # All 4 views MUST retain exact LKG hash and cached floor
    assert ctrl.config_hash == lkg_hash
    assert ctrl.executor.config_hash == lkg_hash
    assert ctrl.risk.config_hash == lkg_hash
    assert ctrl.risk.greek_engine.config_hash == lkg_hash
    assert ctrl.risk.greek_engine.cash_floor_usd == pytest.approx(lkg_floor)

    # Readiness flags MUST report degraded / entry_ready=False / protection_ready=True
    assert status["status"] == "degraded"
    assert status["config_reload_failed"] is True
    assert status["data_ready"] is False
    assert status["entry_ready"] is False
    assert status["protection_ready"] is True

    # New entries MUST be suspended, while protective management MUST have executed and placed the stop sell!
    assert len(entries_called) == 0, "New entries must be suspended after failed config reload"
    assert len(protection_called) == 1, "Protective management MUST still run after failed config reload"
    assert any(
        p["tool"] == "place_equity_order" and p["args"].get("symbol") == "AAPL" and p["args"].get("side") == "sell"
        for p in broker.placed_orders
    ), f"Expected protective AAPL stop-sell to submit under LKG policy, placed={broker.placed_orders}"

    # Cycle 2 Defect #4 (Finding #3): Container-type & cross-field corrupt configs MUST also fail
    # `_reload_config_atomic()` atomically and NEVER crash `Controller.cycle()` or interrupt protection!
    orig_good_cfg = json.loads((live_snapshot_master / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    for bad_patch in (
        {"themes": "not-a-dict"},
        {"symbols": 123},
        {"options_core_universe": "SPY"},
        {"tenor_prohibited_dte": 10, "tenor_min_dte": 7},
    ):
        corrupt_c = {**copy.deepcopy(orig_good_cfg), **bad_patch}
        cfg_path.write_text(json.dumps(corrupt_c, indent=2), encoding="utf-8")
        st_sub = ctrl.cycle()
        assert ctrl.config_hash == lkg_hash
        assert ctrl.executor.config_hash == lkg_hash
        assert ctrl.risk.config_hash == lkg_hash
        assert ctrl.risk.greek_engine.config_hash == lkg_hash
        assert st_sub["config_reload_failed"] is True
        assert st_sub["status"] == "degraded"
        assert st_sub["protection_ready"] is True
        assert st_sub["entry_ready"] is False
    assert len(protection_called) == 5, "Protective management must run on every corrupt-config cycle"
    assert len(entries_called) == 0, "New entries must remain suspended on every corrupt-config cycle"


def test_03f_fractional_market_exit_slippage_guard_and_emergency_override(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Finding #6: Widening spread ($80/$101) & tight adverse bid drop ($95/$95.02) blocked; emergency override logged."""
    sandbox = _make_sandbox(
        live_snapshot_master, tmp_path / "t03f_exit_slip", include_trading_memory=False
    )
    live_cfg = json.loads((sandbox / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    ledger = Ledger(sandbox / "database" / "control.db")
    broker = DeterministicRobinhoodMCPBroker()
    executor = ExecutionService(live_cfg, ledger, broker)

    now_dt = dt.datetime.now(dt.timezone.utc)
    acct = _build_flat_live_account(now_dt)
    acct["positions"] = {"AAPL": {"quantity": 0.5, "sellable": 0.5, "market_value": 50.0}}

    orig_q = {
        "symbol": "AAPL",
        "bid": 99.99,
        "ask": 100.00,
        "observed_at": now_dt.isoformat(),
        "received_at": now_dt.isoformat(),
        "source": "robinhood",
        "synthetic": False,
    }

    def _frac_intent(ref_id: str, *, emergency: bool = False, emerg_reason: str = "") -> OrderIntent:
        return OrderIntent(
            ref_id=ref_id,
            account_number=ACCOUNT_NUMBER,
            asset="equity",
            symbol="AAPL",
            side="sell",
            quantity=0.5,
            limit_price=99.99,
            effect="close",
            strategy_id="protection",
            quote=orig_q,
            market_hours="regular_hours",
            order_type="market",
            allow_fractional_market_residual=True,
            max_slippage_pct=0.02,
            emergency_exit_authorized=emergency,
            emergency_exit_reason=emerg_reason,
        )

    # 1. Widening spread ($80 / $101) -> BLOCKED with 0 broker orders
    res_wide = executor.submit(
        _frac_intent("c2-frac-wide"),
        acct,
        refresh_quote=lambda i, a: {**orig_q, "bid": 80.00, "ask": 101.00, "observed_at": utcnow(), "received_at": utcnow()},
    )
    assert res_wide["state"] == "blocked"
    assert len(broker.placed_orders) == 0

    # 2. Tight adverse bid drop ($95.00 / $95.02) -> BLOCKED with 0 broker orders
    res_drop = executor.submit(
        _frac_intent("c2-frac-drop"),
        acct,
        refresh_quote=lambda i, a: {**orig_q, "bid": 95.00, "ask": 95.02, "observed_at": utcnow(), "received_at": utcnow()},
    )
    assert res_drop["state"] == "blocked"
    assert len(broker.placed_orders) == 0

    # 3. Emergency override (`emergency_exit_authorized=True`) -> EXECUTED & audited!
    res_emerg = executor.submit(
        _frac_intent("c2-frac-emerg", emergency=True, emerg_reason="hard_stop_flash_crash"),
        acct,
        refresh_quote=lambda i, a: {**orig_q, "bid": 80.00, "ask": 101.00, "observed_at": utcnow(), "received_at": utcnow()},
    )
    assert res_emerg["state"] == "confirmed"
    assert res_emerg.get("emergency_slippage_override") is True
    assert len(broker.placed_orders) == 1

    with ledger.connect() as c:
        ev = c.execute(
            "SELECT kind, payload FROM events WHERE event_id=?",
            ("emergency_slippage_override:c2-frac-emerg:post_review",),
        ).fetchone()
    assert ev is not None
    assert ev["kind"] == "emergency_slippage_override"
    ev_pay = json.loads(ev["payload"])
    assert ev_pay["emergency_exit_authorized"] is True
    assert ev_pay["emergency_exit_reason"] == "hard_stop_flash_crash"

    # 4. Cycle 2 Defect #5 (Finding #6): Controller.monitor_protection fractional equity hard stop (`reason='stop'`)
    # authorizes emergency_exit_authorized=True on -3.06% post-review bid drop & persists emergency_slippage_override,
    # whereas a non-stop fractional target exit remains blocked!
    sb_prot = _make_sandbox(
        live_snapshot_master, tmp_path / "t03f_controller_frac_stop", include_trading_memory=False
    )
    # Broker returns $98.00 initial quote then $95.00 (-3.06% drop) on post-review refresh
    quote_calls = {"n": 0}

    class _DroppingQuoteBroker(DeterministicRobinhoodMCPBroker):
        def call(self, name, arguments=None):
            if name == "get_equity_quotes":
                syms = [str(s).upper() for s in (arguments or {}).get("symbols", [])]
                if "AAPL" in syms:
                    quote_calls["n"] += 1
                    px = ("98.00", "98.04") if quote_calls["n"] % 2 == 1 else ("95.00", "95.02")
                    self.equity_quotes["AAPL"] = {
                        "symbol": "AAPL",
                        "bid_price": px[0],
                        "ask_price": px[1],
                        "last_trade_price": px[0],
                    }
            return super().call(name, arguments)

    drop_broker = _DroppingQuoteBroker()
    ctrl_f = Controller(sb_prot, broker=drop_broker)
    ctrl_f.config["enable_legacy_writer_process_scan"] = False
    ctrl_f.config["equity_unwind_enabled"] = False
    acct_frac = _build_flat_live_account(dt.datetime.now(dt.timezone.utc))
    acct_frac["positions"] = {
        "AAPL": {
            "quantity": 0.5,
            "sellable": 0.5,
            "average_cost": 100.0,
            "current_price": 98.00,
            "market_value": 49.0,
        }
    }
    acct_frac["quotes"] = {
        "AAPL": {
            "symbol": "AAPL",
            "bid": 98.00,
            "ask": 98.04,
            "last": 98.02,
            "observed_at": utcnow(),
            "received_at": utcnow(),
            "source": "robinhood",
            "synthetic": False,
        }
    }
    # Case 4a: Hard stop (`stop=99.00 > bid 98.00`, reason='stop') -> executes with emergency override!
    ctrl_f.ledger.set(
        "protection",
        {
            "AAPL": {
                "position_id": "pos-frac-stop-1",
                "stop": 99.00,
                "target": 120.00,
                "high": 106.00,
                "trail_fraction": 0.06,
                "scaled_out": True,
            }
        },
    )
    acct_frac["positions"]["AAPL"]["average_cost"] = 106.0
    props_stop = ctrl_f.monitor_protection(acct_frac, session=_wed_market_session())
    assert len(props_stop) == 1
    assert props_stop[0]["reason"] == "stop"
    assert props_stop[0]["result"]["state"] == "confirmed"
    assert props_stop[0]["result"].get("emergency_slippage_override") is True
    assert len(drop_broker.placed_orders) == 1
    with ctrl_f.ledger.connect() as c:
        ov_rows = c.execute("SELECT payload FROM events WHERE kind='emergency_slippage_override'").fetchall()
    assert any(json.loads(r[0]).get("emergency_exit_reason") == "protective_equity_stop" for r in ov_rows)

    # Case 4b: Non-stop target (`average_cost=97.50, stop=80.00, target=97.80 <= bid 98.00`, reason='target') -> stays BLOCKED!
    quote_calls["n"] = 0
    acct_frac["positions"]["AAPL"]["average_cost"] = 97.50
    ctrl_f.ledger.set(
        "protection",
        {
            "AAPL": {
                "position_id": "pos-frac-tgt-2",
                "stop": 80.00,
                "target": 97.80,
                "high": 98.00,
                "trail_fraction": 0.15,
                "scaled_out": True,
            }
        },
    )
    # Mark previous stop intent terminal so same-symbol pending check doesn't block before slippage guard
    for p_row in ctrl_f.ledger.pending():
        ctrl_f.ledger.update_intent(p_row["ref_id"], "filled", p_row["broker_id"])
    props_tgt = ctrl_f.monitor_protection(acct_frac, session=_wed_market_session())
    assert len(props_tgt) == 1
    assert props_tgt[0]["reason"] == "target"
    assert props_tgt[0]["result"]["state"] == "blocked"
    assert len(drop_broker.placed_orders) == 1, "Non-stop fractional target must remain blocked on >1.5% adverse drop"


# =============================================================================
# TEST 4: Subprocess Environment Parity (PYTEST_CURRENT_TEST set vs unset)
# =============================================================================
def test_04_subprocess_env_parity_pytest_current_test_set_vs_unset(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Finding #18: Fresh subprocesses with PYTEST_CURRENT_TEST unset vs set make identical live decisions."""
    sandbox_ok = _make_sandbox(
        live_snapshot_master, tmp_path / "t04_parity_ok", include_trading_memory=False
    )
    sandbox_nodisc = _make_sandbox(
        live_snapshot_master,
        tmp_path / "t04_parity_nodisc",
        include_discovery=False,
        include_trading_memory=False,
    )

    probe_code = """
import datetime as dt, json, os, pathlib, sys
sys.path.insert(0, sys.argv[1])
from trading_control.ledger import Ledger
from trading_control.risk import RiskManager
from trading_control.service import Controller
from trading_control.types import OrderIntent

sb_ok = pathlib.Path(sys.argv[2])
sb_no = pathlib.Path(sys.argv[3])
cfg = json.loads((sb_ok / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
now_dt = dt.datetime(2026, 12, 2, 14, 35, 0, tzinfo=dt.timezone.utc)

acct = {
    "account_number": "YOUR_RH_ACCOUNT_ID", "equity": 3096.37, "cash": 3096.37, "buying_power": 3096.37,
    "complete": True, "exposure_complete": True, "observed_at": now_dt.isoformat(),
    "option_level": "option_level_2", "limited_margin": True, "positions": {}, "option_positions": {},
    "orders": [], "planned_risk": 0.0, "options_maximum_loss": 0.0, "option_exposure": {},
    "theme_exposure": {}, "market_regime": "BULL", "options_centric_mode": True,
}
def make_opt(ref, px):
    return OrderIntent(
        ref_id=ref, account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="SOFI", side="buy",
        quantity=1, limit_price=px, effect="open", strategy_id="options_momentum_breakout",
        model_version="options_breakout_v1", theme="fintech_banking", direction="debit",
        expected_net_profit=18.5, planned_loss=px*100.0, maximum_loss=px*100.0,
        generated_at=(now_dt - dt.timedelta(seconds=2)).isoformat(),
        expires_at=(now_dt + dt.timedelta(minutes=5)).isoformat(),
        legs=({"option_id": "opt-sofi-1", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},),
        quote={
            "symbol": "SOFI", "instrument_id": "opt-sofi-1", "option_type": "call",
            "bid": max(0.01, px - 0.02), "ask": px, "delta": 0.45, "gamma": 0.04, "theta": -0.02,
            "dte": 16, "spot": 15.0, "observed_at": now_dt.isoformat(), "received_at": now_dt.isoformat(),
            "source": "robinhood", "synthetic": False,
        },
    )

rm_ok = RiskManager(cfg, Ledger(sb_ok / "database" / "control.db", readonly=True))
rm_no = RiskManager(cfg, Ledger(sb_no / "database" / "control.db", readonly=True))

d_pos = rm_ok.evaluate(make_opt("p-pos", 1.50), acct, now=now_dt)
d_flr = rm_ok.evaluate(make_opt("p-flr", 22.00), acct, now=now_dt)
d_nod = rm_no.evaluate(make_opt("p-nod", 1.50), acct, now=now_dt)

class _B:
    schemas = {}
    allow_writes = False
    rate = 3.0
ctrl = Controller(sb_ok, broker=_B())
lw_hit = ctrl.legacy_writers(cmdlines=[["python.exe", "options_live_runner.py"]])
lw_empty = ctrl.legacy_writers(cmdlines=[])

out = {
    "pos": [d_pos.allowed, d_pos.reason, d_pos.binding_constraint],
    "floor": [d_flr.allowed, d_flr.reason, d_flr.binding_constraint],
    "no_disc": [d_nod.allowed, d_nod.reason, d_nod.binding_constraint],
    "lw_hit": lw_hit,
    "lw_empty": lw_empty,
}
print(json.dumps(out, sort_keys=True))
"""

    results = {}
    for label, set_env in (("unset", False), ("set", True)):
        env = dict(os.environ)
        if set_env:
            env["PYTEST_CURRENT_TEST"] = "control_tests/test_c2_live_open_simulation.py::parity_probe"
        else:
            env.pop("PYTEST_CURRENT_TEST", None)
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, str(REPO_ROOT), str(sandbox_ok), str(sandbox_nodisc)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        results[label] = json.loads(proc.stdout.strip().splitlines()[-1])

    assert results["unset"] == results["set"], f"Env parity mismatch! unset={results['unset']} vs set={results['set']}"
    assert results["unset"]["pos"][0] is True
    assert results["unset"]["floor"][0] is False
    assert results["unset"]["floor"][2] == "hard_cash_floor"
    assert results["unset"]["no_disc"][0] is False
    assert results["unset"]["no_disc"][2] == "discovery_veto_unavailable"
    assert results["unset"]["lw_hit"] == ["options_live_runner.py"]
    assert results["unset"]["lw_empty"] == []


# =============================================================================
# TEST 5: Cycle 2 Closure Verification — Findings #10, #17, and #18
# =============================================================================
def test_05_c2_live_source_calibration_ps1_protection_only_and_standalone_parity(
    live_snapshot_master: pathlib.Path, tmp_path: pathlib.Path
):
    """Verify Cycle 2 Defects #1 (Finding #10), #2 (Finding #17), and #6 (Finding #18) are permanently closed."""
    from trading_control.service import _normalize_source_domain

    # --- Defect #1 (Finding #10): Live control.db & discovery.db source_calibration clean + poison ignored ---
    sandbox = _make_sandbox(
        live_snapshot_master, tmp_path / "t05_c2_closures", include_trading_memory=False
    )
    allowed_v2_domains: set[str] = set()
    for db_name in ("control.db", "discovery.db"):
        with sqlite3.connect(f"file:{(sandbox / 'database' / db_name).as_posix()}?mode=ro", uri=True) as conn:
            row = conn.execute("SELECT value FROM state WHERE key='source_calibration'").fetchone()
            assert row is not None
            cal = json.loads(row[0])
            assert (
                cal.get("vintage") == "signed_benchmark_v2"
                or cal.get("vintage_separation") == "signed_benchmark_v2_vs_legacy_unsigned"
            ), f"Live {db_name} source_calibration missing v2 vintage separation marker: {sorted(cal.keys())}"
            for src_item in (cal.get("sources") or []):
                assert isinstance(src_item, dict)
                v_tag = str(src_item.get("vintage") or "").strip()
                assert v_tag != "", f"Untagged source_calibration entry in live {db_name}: {src_item}"
                dir_n = int(src_item.get("directional_samples") or src_item.get("eligible_directional_samples") or 0)
                samp_n = int(src_item.get("samples") or 0)
                if v_tag != "signed_benchmark_v2":
                    assert samp_n == 0 and dir_n == 0, (
                        f"Non-v2 source_calibration entry carries non-zero samples in live {db_name}: {src_item}"
                    )
                elif dir_n >= 3:
                    nd = _normalize_source_domain(str(src_item.get("source") or src_item.get("source_domain") or ""))
                    if nd:
                        allowed_v2_domains.add(nd)

    with sqlite3.connect(f"file:{(sandbox / 'database' / 'sediment_ledger.db').as_posix()}?mode=ro", uri=True) as sc:
        sed_domains = {
            _normalize_source_domain(str(r[0]))
            for r in sc.execute("SELECT source_domain FROM source_trust_registry").fetchall()
            if r[0]
        }

    ctrl = Controller(sandbox, broker=DeterministicRobinhoodMCPBroker())
    ctrl.catalyst_score("SOFI")
    trust_map = getattr(ctrl, "_trust_map_cached", {}) or {}
    unverified_domains = set(trust_map.keys()) - sed_domains - allowed_v2_domains
    assert unverified_domains == set(), f"Unexpected unverified domains in trust_map: {unverified_domains}"
    assert "9to5toys.com" not in trust_map
    assert "6abc.com" not in trust_map

    # Inject pre-R2 unsigned & non-v2 entries directly into sandbox control.db and prove service.py ignores them
    ctrl.ledger.set(
        "source_calibration",
        {
            "at": utcnow(),
            "sources": [
                {"source": "unsigned-poison.example", "samples": 20, "directional_samples": 0, "mean_signed_return": 0.08},
                {"source": "novintage-poison.example", "samples": 20, "directional_samples": 20, "mean_signed_return": 0.08},
                {"source": "too-few-v2.example", "vintage": "signed_benchmark_v2", "samples": 2, "directional_samples": 2, "mean_signed_return": 0.08},
            ],
        },
    )
    ctrl._trust_map_ts = 0.0
    ctrl.catalyst_score("SOFI")
    trust_map_after = getattr(ctrl, "_trust_map_cached", {}) or {}
    assert "unsigned-poison.example" not in trust_map_after
    assert "novintage-poison.example" not in trust_map_after
    assert "too-few-v2.example" not in trust_map_after

    # --- Defect #2 (Finding #17): trading_system_control.ps1 resolves protection_only cleanly ---
    ps_exe = shutil.which("pwsh") or shutil.which("powershell.exe")
    assert ps_exe is not None, "PowerShell executable required for Finding #17 check"
    ps_sb = tmp_path / "t05_ps1_protection_only"
    (ps_sb / "logs").mkdir(parents=True, exist_ok=True)
    (ps_sb / "trading_control").mkdir(parents=True, exist_ok=True)
    shutil.copy2(sandbox / "trading_control" / "config.json", ps_sb / "trading_control" / "config.json")
    shutil.copy2(
        sandbox / "trading_control" / "discovery_config.json",
        ps_sb / "trading_control" / "discovery_config.json",
    )
    now_iso = utcnow()
    gen_id = "gen-c2-f17-verify"
    alive_pid = os.getpid()
    (ps_sb / "logs" / "system_generation.json").write_text(
        json.dumps({"generation_id": gen_id, "updated_at": now_iso}), encoding="utf-8"
    )
    (ps_sb / "logs" / "scheduler_health.json").write_text(
        json.dumps(
            {
                "supervisor_pid": alive_pid,
                "controller_pid": alive_pid,
                "research_pid": alive_pid,
                "status": "healthy",
                "updated_at": now_iso,
                "generation_id": gen_id,
            }
        ),
        encoding="utf-8",
    )

    def _run_ps_status(data_ready_val: bool, exposure_complete_val: bool) -> Dict[str, Any]:
        (ps_sb / "logs" / "control_health.json").write_text(
            json.dumps(
                {
                    "observed_at": now_iso,
                    "status": "protection_only",
                    "generation_id": gen_id,
                    "data_ready": data_ready_val,
                    "protection_ready": True,
                    "entry_ready": False,
                    "mode": "live",
                    "exposure_complete": exposure_complete_val,
                    "orders_pagination_complete": True,
                    "positions_pagination_complete": True,
                    "option_valuation_complete": True,
                    "config_reload_failed": False,
                    "research_degraded": False,
                    "halt": {"reason": "operator pause"},
                    "equity": 3096.37,
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                ps_exe,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "scripts" / "trading_system_control.ps1"),
                "-Action",
                "Status",
                "-Root",
                str(ps_sb),
                "-LocalSandboxMode",
                "-Json",
                "-NoPause",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return json.loads(proc.stdout)

    rep_prot = _run_ps_status(data_ready_val=True, exposure_complete_val=True)
    ctrl_stage_prot = next(s for s in rep_prot["Stages"] if s["Stage"] == "control:run")
    assert rep_prot["DataReadiness"] is True
    assert rep_prot["ProtectionReadiness"] is True
    assert rep_prot["EntryReadiness"] is False
    assert ctrl_stage_prot["Status"] == "PROTECTION_ONLY"

    rep_deg = _run_ps_status(data_ready_val=False, exposure_complete_val=True)
    ctrl_stage_deg = next(s for s in rep_deg["Stages"] if s["Stage"] == "control:run")
    assert rep_deg["DataReadiness"] is False
    assert ctrl_stage_deg["Status"] == "DEGRADED"

    # --- Defect #6 (Finding #18): Fresh-subprocess parity for options_live_runner & weekend_historical_regression ---
    reg_db = tmp_path / "t05_small_n_reg.db"
    with sqlite3.connect(reg_db) as rc:
        rc.execute(
            """
            CREATE TABLE campaign_regression_parameters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                calibrated_at TEXT, strategy_name TEXT, min_catalyst_score REAL,
                rapid_tp_pct REAL, post_spike_dip_exit_pct REAL, stop_loss_pct REAL,
                win_rate REAL, profit_factor REAL, sharpe_ratio REAL,
                sample_count INTEGER, metadata_json TEXT
            )
            """
        )
        rc.execute(
            """
            INSERT INTO campaign_regression_parameters (
                calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                sharpe_ratio, sample_count, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("2026-12-01T21:00:00+00:00", "options_breakout_v1", 0.55, 35.0, 12.0, 22.0, 0.65, 1.5, 1.2, 3, "{}"),
        )
        rc.commit()

    parity_code_18 = """
import datetime as dt, json, sys
from zoneinfo import ZoneInfo
sys.path.insert(0, sys.argv[1])
import options_live_runner as olr
from engine.weekend_historical_regression import load_calibrated_regression_parameters

now_et = dt.datetime(2026, 12, 2, 9, 32, 0, tzinfo=ZoneInfo("America/New_York"))
exit_res = olr.evaluate_option_position_exit(
    side="long",
    avg_open=0.35,
    bid=0.40,
    ask=0.42,
    mark=0.41,
    prev_hwm=0.45,
    dte_days=16,
    exp_date="2026-12-18",
    now_et=now_et,
    calib_opt_tp=35.0,
    calib_opt_dip=10.0,
    calib_opt_sl=22.0,
)
reg_def = load_calibrated_regression_parameters(
    db_path=sys.argv[2],
    strategy_name="options_breakout_v1",
    allow_state_fallback=False,
)
reg_opt = load_calibrated_regression_parameters(
    db_path=sys.argv[2],
    strategy_name="options_breakout_v1",
    allow_state_fallback=False,
    allow_synthetic_small_n=True,
)
print(json.dumps({
    "eff_calib_opt_sl": exit_res.get("eff_calib_opt_sl"),
    "is_opening_bell_cooldown": exit_res.get("is_opening_bell_cooldown"),
    "exit_reason": exit_res.get("exit_reason"),
    "reg_def_is_default": bool(reg_def.get("is_default")) if isinstance(reg_def, dict) else (reg_def is None),
    "reg_opt_sample_count": reg_opt.get("sample_count") if isinstance(reg_opt, dict) else None,
}, sort_keys=True))
"""
    sub18 = {}
    for label, set_env in (("unset", False), ("set", True)):
        env = dict(os.environ)
        if set_env:
            env["PYTEST_CURRENT_TEST"] = "control_tests/test_c2_live_open_simulation.py::parity_18"
        else:
            env.pop("PYTEST_CURRENT_TEST", None)
        proc = subprocess.run(
            [sys.executable, "-c", parity_code_18, str(REPO_ROOT), str(reg_db)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"parity_18 ({label}) failed: rc={proc.returncode} stderr={proc.stderr}"
        sub18[label] = json.loads(proc.stdout.strip().splitlines()[-1])

    assert sub18["unset"] == sub18["set"], f"Finding #18 env parity mismatch: {sub18}"
    assert sub18["unset"]["eff_calib_opt_sl"] == pytest.approx(34.29, abs=0.05)
    assert sub18["unset"]["is_opening_bell_cooldown"] is True
    assert sub18["unset"]["reg_def_is_default"] is True
    assert sub18["unset"]["reg_opt_sample_count"] == 3
