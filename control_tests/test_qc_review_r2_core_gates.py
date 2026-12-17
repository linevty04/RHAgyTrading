"""Adversarial regression & counterexample suite for Cycle 1 Wave A (r2-core-gates).

Reproduces and verifies Findings #1, #2, #3, #4, #5, #6, and Environment Parity (line 146)
from C:\\temp\\3rd_Party_Review.md strictly using isolated tmp_path stores and fake brokers.
Zero production database/*.db files are touched.
"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from trading_control.broker import Broker, BrokerError
from trading_control.cli import authorize_policy, main as cli_main
from trading_control.discovery_store import DiscoveryStore
from trading_control.execution import ExecutionService
from trading_control.ledger import Ledger
from trading_control.portfolio_greeks import PortfolioGreekEngine
from trading_control.risk import RiskManager, check_discovery_veto, check_discovery_veto_status
from trading_control.types import (
    OrderIntent,
    RiskDecision,
    compute_config_hash,
    compute_policy_manifest,
    validate_control_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _seed_fresh_discovery_db(db_dir: Path, now: datetime | None = None) -> Path:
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


def _close_tmp_file_handlers(root_dir: Path):
    root_str = str(Path(root_dir).resolve()).lower()
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        fn = getattr(h, "baseFilename", None)
        if fn and str(Path(fn).resolve()).lower().startswith(root_str):
            root_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass


# ==============================================================================
# Finding #1 (Critical - C03): Tri-state single-order lookup & reservation safety
# ==============================================================================


def test_f1_lookup_order_by_id_tristate_all_ambiguous_replies_unavailable(tmp_path):
    creds = tmp_path / "creds.json"
    creds.write_text(json.dumps({"accessToken": "tok", "serverUrl": "https://agent.robinhood.com/mcp/trading"}))
    b = Broker(creds, allow_writes=False)
    try:
        b.schemas = {
            "get_equity_order": {
                "inputSchema": {
                    "properties": {"account_number": {"type": "string"}, "order_id": {"type": "string"}},
                    "required": ["order_id"],
                }
            },
            "get_option_order": {
                "inputSchema": {
                    "properties": {"account_number": {"type": "string"}, "order_id": {"type": "string"}},
                    "required": ["order_id"],
                }
            },
        }

        ambiguous_cases = [
            ("null_order", {"order": None}, "null_order_payload"),
            ("null_orders", {"orders": None}, "null_orders_list"),
            ("null_results", {"results": None}, "null_orders_list"),
            ("empty_dict", {}, "empty_or_non_dict_response"),
            ("none_body", None, "empty_or_non_dict_response"),
            ("non_dict_list", [], "empty_or_non_dict_response"),
            ("missing_container_key", {"status": "ok"}, "missing_expected_container_key"),
            ("mismatched_order_id", {"order": {"id": "ord-OTHER", "state": "filled"}}, "mismatched_order_id"),
            ("missing_returned_id", {"order": {"state": "filled"}}, "missing_returned_order_id"),
            (
                "mismatched_account_plain",
                {"order": {"id": "ord-1", "account_number": "WRONG-ACCT", "state": "filled"}},
                "mismatched_account_number",
            ),
            (
                "mismatched_account_url",
                {"order": {"id": "ord-1", "account": "https://api.robinhood.com/accounts/WRONG-ACCT/", "state": "filled"}},
                "mismatched_account_number",
            ),
            (
                "list_foreign_account_row",
                {"orders": [{"id": "ord-2", "account_number": "WRONG-ACCT", "state": "filled"}]},
                "mismatched_account_number",
            ),
            ("list_null_element", {"orders": [None]}, "malformed_order_element"),
            ("truncated_list", {"orders": [], "next": "cursor-2"}, "truncated_lookup_list"),
        ]

        for label, payload, expected_reason in ambiguous_cases:
            b.call = lambda _name, _args, _p=payload: _p
            res = b.lookup_order_by_id("equity", "ord-1", account_number="YOUR_RH_ACCOUNT_ID")
            assert res["status"] == "unavailable", f"{label}: got {res}"
            assert res["order"] is None, f"{label}: got {res}"
            assert res["reason"] == expected_reason, f"{label}: got {res}"
            # get_order_by_id MUST NEVER collapse ambiguous/null broker replies to None!
            with pytest.raises(BrokerError):
                b.get_order_by_id("equity", "ord-1", account_number="YOUR_RH_ACCOUNT_ID")
            with pytest.raises(BrokerError):
                b.get_order_by_id("equity", "ord-1", account_number="YOUR_RH_ACCOUNT_ID", strict=True)
            assert b.get_order_by_id("equity", "ord-1", account_number="YOUR_RH_ACCOUNT_ID", return_status=True) == res

        # Transport / BrokerError -> unavailable (never absent!)
        def _raise_err(_name, _args):
            raise BrokerError("HTTP 503 service unavailable")

        b.call = _raise_err
        err_res = b.lookup_order_by_id("equity", "ord-1", account_number="YOUR_RH_ACCOUNT_ID")
        assert err_res["status"] == "unavailable"
        assert err_res["order"] is None
        assert err_res["raw_present"] is False
        assert "broker_error" in err_res["reason"]
        with pytest.raises(BrokerError):
            b.get_order_by_id("equity", "ord-1", account_number="YOUR_RH_ACCOUNT_ID")
    finally:
        b.close()


def test_f1_lookup_order_by_id_found_absent_and_restart_reservation_preservation(tmp_path):
    creds = tmp_path / "creds.json"
    creds.write_text(json.dumps({"accessToken": "tok", "serverUrl": "https://agent.robinhood.com/mcp/trading"}))
    b = Broker(creds, allow_writes=False)
    try:
        b.schemas = {
            "get_equity_order": {
                "inputSchema": {
                    "properties": {"account_number": {"type": "string"}, "order_id": {"type": "string"}},
                    "required": ["order_id"],
                }
            }
        }
        # Found with matching ID + Robinhood account URL
        b.call = lambda _n, _a: {
            "order": {
                "id": "brk-f1",
                "account": "https://api.robinhood.com/accounts/YOUR_RH_ACCOUNT_ID/",
                "state": "filled",
                "quantity": "10",
                "cumulative_quantity": "10",
            }
        }
        found = b.lookup_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID")
        assert found["status"] == "found"
        assert found["order"]["id"] == "brk-f1"
        assert b.get_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID")["id"] == "brk-f1"

        # Explicitly absent ONLY on valid non-null empty lists []
        for empty_payload in (
            {"orders": []},
            {"results": []},
        ):
            b.call = lambda _n, _a, _p=empty_payload: _p
            absent = b.lookup_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID")
            assert absent["status"] == "absent"
            assert absent["order"] is None
            assert absent["raw_present"] is True
            assert b.get_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID") is None
            assert b.get_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID", strict=True) is None

        # Wave D1 (Finding #1): Non-empty list with ONLY mismatched order IDs -> unavailable (mismatched_order_id), NEVER absent!
        for mismatch_list_payload in (
            {"orders": [{"id": "brk-other", "account_number": "YOUR_RH_ACCOUNT_ID", "state": "filled"}]},
            {"results": [{"id": "ord-WRONG", "account_number": "YOUR_RH_ACCOUNT_ID", "state": "canceled"}]},
        ):
            b.call = lambda _n, _a, _p=mismatch_list_payload: _p
            mm = b.lookup_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID")
            assert mm["status"] == "unavailable"
            assert mm["order"] is None
            assert mm["reason"] == "mismatched_order_id"
            with pytest.raises(BrokerError, match="mismatched_order_id"):
                b.get_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID")

        # Missing tool: strict=False returns None (backward compat), strict=True raises BrokerError
        assert b.get_order_by_id("option", "opt-missing") is None
        with pytest.raises(BrokerError):
            b.get_order_by_id("option", "opt-missing", strict=True)

        # Counterexample replay across restart: $120 cash, $20 risk on 300s-old unknown order
        ledger_path = tmp_path / "control.db"
        ledger = Ledger(ledger_path)
        intent = OrderIntent("ref-f1", "YOUR_RH_ACCOUNT_ID", "equity", "F", "buy", 12, 10.0, "open", "momentum", "m1")
        ledger.reserve(intent, RiskDecision(True, "ok", 120.0, 20.0))
        ledger.update_intent("ref-f1", "unknown", "brk-f1")
        old_ts = (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat()
        with ledger.transaction() as c:
            c.execute("UPDATE intents SET created_at=? WHERE ref_id='ref-f1'", (old_ts,))

        # Broker returns {"order": None} -> unavailable -> MUST NOT release reservation!
        b.call = lambda _n, _a: {"order": None}
        st = b.lookup_order_by_id("equity", "brk-f1", account_number="YOUR_RH_ACCOUNT_ID")
        assert st["status"] == "unavailable"
        # Re-open fresh Ledger (simulating process restart) and verify reservation intact
        restarted = Ledger(ledger_path)
        row_after_restart = restarted.intent("ref-f1")
        assert row_after_restart["state"] == "unknown"
        assert row_after_restart["cash"] == pytest.approx(120.0)
        assert row_after_restart["risk"] == pytest.approx(20.0)
        assert len(restarted.unresolved()) == 1

        # Confirmed fill subsequently resolves cleanly and releases reservation
        restarted.broker_order(
            "equity",
            {
                "id": "brk-f1",
                "ref_id": "ref-f1",
                "symbol": "F",
                "state": "filled",
                "quantity": "12",
                "cumulative_quantity": "12",
                "executions": [{"id": "ex-f1-1", "quantity": "12", "price": "10.00"}],
            },
        )
        final_row = restarted.intent("ref-f1")
        assert final_row["state"] == "filled"
        assert final_row["cash"] == pytest.approx(0.0)
        assert final_row["risk"] == pytest.approx(0.0)
    finally:
        b.close()


# ==============================================================================
# Finding #2 (Critical - C08): Complete policy fingerprint & authorize-policy CLI
# ==============================================================================


def test_f2_policy_manifest_sensitivity_to_all_decision_and_risk_settings():
    prod_cfg = json.loads((PROJECT_ROOT / "trading_control/config.json").read_text(encoding="utf-8-sig"))
    base = compute_policy_manifest(
        prod_cfg,
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-001",
        artifact_digests={"calibrator": "sha-aaa"},
    )
    assert base["manifest_version"] == 2
    assert base["decision_policy_hash"]
    assert base["risk_policy_hash"]
    assert base["policy_hash"]

    # 1. Exact review counterexample #1: sniper_min_calibrated_ev_usd 1.50 -> 500
    m_ev = compute_policy_manifest(
        {**prod_cfg, "sniper_min_calibrated_ev_usd": 500.0},
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-001",
        artifact_digests={"calibrator": "sha-aaa"},
    )
    assert m_ev["decision_policy_hash"] != base["decision_policy_hash"]
    assert m_ev["risk_policy_hash"] == base["risk_policy_hash"]
    assert m_ev["policy_hash"] != base["policy_hash"]

    # 2. Exact review counterexample #2: hard_cash_floor_usd 1000 -> 0
    m_floor = compute_policy_manifest(
        {**prod_cfg, "hard_cash_floor_usd": 0.0},
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-001",
        artifact_digests={"calibrator": "sha-aaa"},
    )
    assert m_floor["risk_policy_hash"] != base["risk_policy_hash"]
    assert m_floor["decision_policy_hash"] == base["decision_policy_hash"]
    assert m_floor["policy_hash"] != base["policy_hash"]

    # 3. Exact review counterexample #3: hard_aggregate_risk_ceiling 0.75 -> 0.01
    m_ceil = compute_policy_manifest(
        {**prod_cfg, "hard_aggregate_risk_ceiling": 0.01},
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-001",
        artifact_digests={"calibrator": "sha-aaa"},
    )
    assert m_ceil["risk_policy_hash"] != base["risk_policy_hash"]
    assert m_ceil["decision_policy_hash"] == base["decision_policy_hash"]
    assert m_ceil["policy_hash"] != base["policy_hash"]

    # 4. Other executable decision/risk settings + code_revision + artifact_digests
    for key, new_val in (
        ("sniper_min_abs_delta", 0.45),
        ("sniper_maker_max_spread_pct", 0.10),
        ("abtp_runner_min_edge_usd", 5.0),
        ("cvar_kelly_max_f", 0.20),
        ("max_daily_theta_burn_fraction", 0.01),
        ("pdt_hard_limit_tokens", 3),
    ):
        m_ch = compute_policy_manifest(
            {**prod_cfg, key: new_val},
            asset="option",
            strategy_id="options_momentum_breakout",
            version="options_breakout_v1",
            code_revision="rev-001",
            artifact_digests={"calibrator": "sha-aaa"},
        )
        assert m_ch["policy_hash"] != base["policy_hash"], f"Changing {key} did not alter policy_hash"

    m_rev = compute_policy_manifest(
        prod_cfg,
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-002",
        artifact_digests={"calibrator": "sha-aaa"},
    )
    assert m_rev["policy_hash"] != base["policy_hash"]

    m_art = compute_policy_manifest(
        prod_cfg,
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-001",
        artifact_digests={"calibrator": "sha-bbb"},
    )
    assert m_art["policy_hash"] != base["policy_hash"]

    # 4b. Wave D1 (Finding #2): `themes` governs theme_exposure/cluster caps and MUST bind into risk_policy_hash!
    themes_changed = {**prod_cfg, "themes": {**(prod_cfg.get("themes") or {}), "SPY": "custom_override_cluster"}}
    m_themes = compute_policy_manifest(
        themes_changed,
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-001",
        artifact_digests={"calibrator": "sha-aaa"},
    )
    assert m_themes["risk_policy_hash"] != base["risk_policy_hash"]
    assert m_themes["decision_policy_hash"] == base["decision_policy_hash"]
    assert m_themes["policy_hash"] != base["policy_hash"]

    # 5. Non-decision infra keys MUST NOT churn the policy fingerprint
    infra_changed = {
        **prod_cfg,
        "poll_seconds": 30,
        "requests_per_second": 5,
        "broker": {"requests_per_second": 5.0},
        "research_workers": 8,
        "cache_limit_gib": 32,
        "monthly_ai_budget_usd": 50,
        "symbols": ["SPY"],
        "account_number": "DIFFERENT-ACCT",
    }
    m_infra = compute_policy_manifest(
        infra_changed,
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
        code_revision="rev-001",
        artifact_digests={"calibrator": "sha-aaa"},
    )
    assert m_infra["policy_hash"] == base["policy_hash"]
    assert m_infra["decision_policy_hash"] == base["decision_policy_hash"]
    assert m_infra["risk_policy_hash"] == base["risk_policy_hash"]


def test_f2_risk_gate_status_hashes_revocation_and_cli_authorize_policy(tmp_path):
    root = tmp_path
    (root / "database").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    _seed_fresh_discovery_db(root / "database", now=now)

    cfg = _base_cfg(
        sniper_min_calibrated_ev_usd=1.50,
        hard_cash_floor_usd=1000.0,
        hard_cash_floor_nav_fraction=0.30,
        hard_aggregate_risk_ceiling=0.75,
        hard_options_loss_ceiling=0.70,
        hard_theme_ceiling=0.75,
    )
    (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")
    ledger = Ledger(root / "database/control.db")

    q = _fresh_quote(
        "SPY", bid=1.45, ask=1.50, now=now, instrument_id="opt-f2",
        dte=14, theta=-0.01, delta=0.40, spot=500.0, strike_price=500.0, iv=0.25, option_type="call",
    )
    intent = OrderIntent(
        "f2-ord-1", cfg["account_number"], "option", "SPY", "buy", 1, 1.50, "open",
        "options_momentum_breakout", "options_breakout_v1",
        planned_loss=150.0, maximum_loss=150.0, expected_net_profit=25.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=q, direction="debit",
        legs=({"option_id": "opt-f2", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    acct = _fresh_account(now=now, equity=5000.0, cash=4000.0, buying_power=4000.0)

    rm = RiskManager(cfg, ledger, code_revision="git-rev-1")

    # 1. Missing model -> rejected
    d_miss = rm.evaluate(intent, acct, now=now)
    assert not d_miss.allowed and d_miss.binding_constraint == "model_promotion"

    # 2. Shadow / revoked / retired / data_repair-promoted -> all rejected
    ledger.register_model("options_breakout_v1", "shadow", {})
    assert rm.evaluate(intent, acct, now=now).binding_constraint == "model_promotion"

    ledger.register_model("options_breakout_v1", "revoked", {"revoked": True})
    assert rm.evaluate(intent, acct, now=now).binding_constraint == "model_revoked"

    ledger.register_model("options_breakout_v1", "retired", {})
    assert rm.evaluate(intent, acct, now=now).binding_constraint == "model_revoked"

    m_now = compute_policy_manifest(cfg, asset="option", strategy_id="options_momentum_breakout", version="options_breakout_v1")
    ledger.register_model(
        "options_breakout_v1",
        "production",
        {"operator_authorized": True, "authorization_source": "data_repair", "policy_manifest": m_now},
    )
    assert rm.evaluate(intent, acct, now=now).binding_constraint == "model_authorization"

    ledger.register_model(
        "options_breakout_v1",
        "production",
        {"operator_authorized": False, "walk_forward_mean": None, "policy_manifest": m_now},
    )
    assert rm.evaluate(intent, acct, now=now).binding_constraint == "model_authorization"

    # 3. Authorize via explicit CLI `authorize-policy`
    out_auth = root / "auth.json"
    try:
        cli_main([
            "authorize-policy",
            "--root", str(root),
            "--version", "options_breakout_v1",
            "--asset", "option",
            "--strategy", "options_momentum_breakout",
            "--reference", "OP-TICKET-2026-1202",
            "--status", "production",
            "--code-revision", "git-rev-1",
            "--output", str(out_auth),
        ])
    finally:
        _close_tmp_file_handlers(root)

    auth_res = json.loads(out_auth.read_text(encoding="utf-8"))
    assert auth_res["authorized"] is True
    assert auth_res["policy_hash"]
    assert auth_res["authorization_digest"]
    with ledger.connect() as c:
        ev_cnt = c.execute("SELECT COUNT(*) FROM events WHERE kind='operator_policy_authorization'").fetchone()[0]
    assert ev_cnt == 1

    # Matching config + matching code_revision -> ADMITTED!
    d_ok = rm.evaluate(intent, acct, now=now)
    assert d_ok.allowed, d_ok.reason

    # 4. Changing ANY executable decision or risk setting invalidates approval!
    rm_ev = RiskManager({**cfg, "sniper_min_calibrated_ev_usd": 500.0}, ledger, code_revision="git-rev-1")
    d_ev = rm_ev.evaluate(intent, acct, now=now)
    assert not d_ev.allowed and d_ev.binding_constraint == "decision_policy_hash"

    rm_floor = RiskManager({**cfg, "hard_cash_floor_usd": 0.0}, ledger, code_revision="git-rev-1")
    d_fl = rm_floor.evaluate(intent, acct, now=now)
    assert not d_fl.allowed and d_fl.binding_constraint == "risk_policy_hash"

    rm_ceil = RiskManager({**cfg, "hard_aggregate_risk_ceiling": 0.01}, ledger, code_revision="git-rev-1")
    d_cl = rm_ceil.evaluate(intent, acct, now=now)
    assert not d_cl.allowed and d_cl.binding_constraint == "risk_policy_hash"

    rm_rev = RiskManager(cfg, ledger, code_revision="git-rev-OTHER")
    d_rv = rm_rev.evaluate(intent, acct, now=now)
    assert not d_rv.allowed and d_rv.binding_constraint == "policy_manifest_code_revision"

    # 5. Tampering with authorization_reference in DB breaks tamper-evident digest!
    mod = ledger.model("options_breakout_v1")
    tampered_rep = {**mod["report"], "authorization_reference": "FORGED-REF"}
    ledger.register_model("options_breakout_v1", "production", tampered_rep)
    d_tamp = rm.evaluate(intent, acct, now=now)
    assert not d_tamp.allowed and d_tamp.binding_constraint == "model_authorization"

    # 6. Revoking via authorize_policy immediately blocks and records revocation event
    authorize_policy(
        ledger, cfg,
        version="options_breakout_v1", asset="option",
        strategy_id="options_momentum_breakout", reference="REV-101", status="revoked",
    )
    d_revoked = rm.evaluate(intent, acct, now=now)
    assert not d_revoked.allowed and d_revoked.binding_constraint == "model_revoked"
    with ledger.connect() as c:
        rev_cnt = c.execute("SELECT COUNT(*) FROM events WHERE kind='policy_authorization_revoked'").fetchone()[0]
    assert rev_cnt == 1


# ==============================================================================
# Finding #3 (High - C04/L04): Semantic config validation & two-phase atomic reload
# ==============================================================================


def test_f3_validate_control_config_rejects_bad_types_bounds_and_cross_field():
    # Deployed config.json & fixture config MUST pass cleanly
    prod_cfg = json.loads((PROJECT_ROOT / "trading_control/config.json").read_text(encoding="utf-8-sig"))
    validate_control_config(prod_cfg)
    fix_cfg = json.loads((PROJECT_ROOT / "control_tests/fixtures.json").read_text(encoding="utf-8-sig"))
    validate_control_config(fix_cfg)

    base = _base_cfg()
    invalid_mutations = [
        {"cash_floor_usd": "oops"},
        {"cash_floor_usd": float("nan")},
        {"cash_floor_usd": float("inf")},
        {"cash_floor_usd": None},
        {"cash_floor_usd": True},
        {"cash_floor_usd": -1.0},
        {"hard_cash_floor_usd": -0.01},
        {"hard_aggregate_risk_ceiling": 1.25},
        {"hard_options_loss_ceiling": 0.0},
        {"tenor_min_dte": 40, "tenor_max_dte": 35},
        {"cvar_kelly_min_f": 0.15, "cvar_kelly_max_f": 0.10},
        {"sniper_min_abs_delta": 0.70, "sniper_max_abs_delta": 0.50},
        {"daily_loss_fraction": 0.08, "weekly_loss_fraction": 0.06},
        {"weekly_loss_fraction": 0.20, "drawdown_fraction": 0.15},
        {"mode": "turbo_live"},
        {"account_number": ""},
    ]
    for bad in invalid_mutations:
        with pytest.raises(ValueError):
            validate_control_config({**base, **bad})


def test_f3_two_phase_atomic_reload_preserves_lkg_on_cash_floor_oops(tmp_path):
    now = datetime.now(timezone.utc)
    _seed_fresh_discovery_db(tmp_path, now=now)
    ledger = Ledger(tmp_path / "control.db")
    cfg_lkg = _base_cfg(cash_floor_usd=1000.0, max_cluster_fraction=0.28)
    h_lkg = compute_config_hash(cfg_lkg)

    class _DummyBroker:
        def call(self, name, args):
            if name.startswith("review"):
                return {"order_checks": {}}
            return {"order": {"id": "o-f3", "state": "confirmed"}}

    exec_svc = ExecutionService(cfg_lkg, ledger, _DummyBroker())
    rm = exec_svc.risk
    orig_engine = rm.greek_engine

    # Exact review counterexample: syntactically valid JSON dict with cash_floor_usd="oops"
    bad_cfg = {**cfg_lkg, "cash_floor_usd": "oops", "max_cluster_fraction": 0.05}

    with pytest.raises(ValueError):
        orig_engine.reload_config(bad_cfg)
    assert orig_engine.config_hash == h_lkg
    assert orig_engine.cash_floor_usd == pytest.approx(1000.0)
    assert orig_engine.cluster_cap_pct == pytest.approx(0.28)

    with pytest.raises(ValueError):
        rm.reload_config(bad_cfg)
    assert rm.config_hash == h_lkg
    assert rm.config["cash_floor_usd"] == pytest.approx(1000.0)
    assert rm.greek_engine is orig_engine
    assert rm.greek_engine.config_hash == h_lkg

    with pytest.raises(ValueError):
        exec_svc.reload_config(bad_cfg)
    # ALL four views remain 100% unified at last-known-good policy!
    assert exec_svc.config_hash == h_lkg
    assert exec_svc.config["cash_floor_usd"] == pytest.approx(1000.0)
    assert rm.config_hash == h_lkg
    assert rm.config["cash_floor_usd"] == pytest.approx(1000.0)
    assert rm.greek_engine.config_hash == h_lkg
    assert rm.greek_engine.cash_floor_usd == pytest.approx(1000.0)
    assert rm.greek_engine.cluster_cap_pct == pytest.approx(0.28)

    # Protective close continues cleanly under last-known-good policy after failed reload
    close_intent = OrderIntent(
        "f3-close-1", cfg_lkg["account_number"], "equity", "F", "sell", 5, 10.0, "close",
        "protection", "m1", quote=_fresh_quote("F", 9.99, 10.01, now=now),
    )
    acct = _fresh_account(now=now, positions={"F": {"quantity": 5, "sellable": 5, "market_value": 50.0}})
    assert rm.evaluate(close_intent, acct, now=now).allowed


# ==============================================================================
# Finding #4 (High - C05): Terminal-to-terminal fill protection & venue ordering
# ==============================================================================


def test_f4_filled_then_earlier_canceled_preserves_filled_and_logs_contradiction(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    intent = OrderIntent("ref-f4-1", "YOUR_RH_ACCOUNT_ID", "equity", "F", "buy", 1, 10.0, "open", "momentum", "m1")
    ledger.reserve(intent, RiskDecision(True, "ok", 10.0, 2.0))

    # Exact review counterexample: filled order with $10 execution, then canceled snapshot 10s earlier with no executions
    ledger.broker_order("equity", {
        "id": "brk-f4-1",
        "ref_id": "ref-f4-1",
        "symbol": "F",
        "state": "filled",
        "quantity": "1",
        "cumulative_quantity": "1",
        "average_price": "10.00",
        "updated_at": "2026-12-02T15:00:10+00:00",
        "executions": [{"id": "exec-f4-1", "quantity": "1", "price": "10.00", "timestamp": "2026-12-02T15:00:09+00:00"}],
    })
    ledger.broker_order("equity", {
        "id": "brk-f4-1",
        "ref_id": "ref-f4-1",
        "symbol": "F",
        "state": "canceled",
        "quantity": "1",
        "cumulative_quantity": "0",
        "updated_at": "2026-12-02T15:00:00+00:00",
    })

    assert ledger.intent("ref-f4-1")["state"] == "filled"
    assert ledger.intent("ref-f4-1")["cash"] == pytest.approx(0.0)
    with ledger.connect() as c:
        stored = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-f4-1'").fetchone()[0])
        contradictions = c.execute("SELECT payload FROM events WHERE kind='order_state_contradiction'").fetchall()
        fills = c.execute("SELECT event_id FROM events WHERE kind='broker_fill'").fetchall()
    assert stored["state"] == "filled"
    assert stored["cumulative_quantity"] == "1"
    assert len(stored["executions"]) == 1 and stored["executions"][0]["id"] == "exec-f4-1"
    assert len(fills) == 1
    assert len(contradictions) >= 1


def test_f4_all_arrival_permutations_partial_cancel_duplicates_and_correction(tmp_path):
    ledger = Ledger(tmp_path / "control.db")

    # 1. Canceled arrives first, then filled arrives with execution -> resolves to filled + logs contradiction
    i1 = OrderIntent("ref-p1", "YOUR_RH_ACCOUNT_ID", "equity", "F", "buy", 1, 10.0, "open", "momentum", "m1")
    ledger.reserve(i1, RiskDecision(True, "ok", 10.0, 2.0))
    ledger.broker_order("equity", {
        "id": "brk-p1", "ref_id": "ref-p1", "symbol": "F", "state": "canceled",
        "quantity": "1", "cumulative_quantity": "0", "updated_at": "2026-12-02T15:00:00+00:00",
    })
    ledger.broker_order("equity", {
        "id": "brk-p1", "ref_id": "ref-p1", "symbol": "F", "state": "filled",
        "quantity": "1", "cumulative_quantity": "1", "updated_at": "2026-12-02T15:00:10+00:00",
        "executions": [{"id": "ex-p1", "quantity": "1", "price": "10.00"}],
    })
    assert ledger.intent("ref-p1")["state"] == "filled"
    with ledger.connect() as c:
        p1 = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-p1'").fetchone()[0])
        c1 = c.execute("SELECT COUNT(*) FROM events WHERE kind='order_state_contradiction' AND payload LIKE '%brk-p1%'").fetchone()[0]
    assert p1["state"] == "filled" and p1["cumulative_quantity"] == "1" and c1 >= 1

    # 2. Filled arrives first, then LATER canceled with 0 execs -> filled preserved + contradiction logged
    i2 = OrderIntent("ref-p2", "YOUR_RH_ACCOUNT_ID", "equity", "AAPL", "buy", 2, 100.0, "open", "momentum", "m1")
    ledger.reserve(i2, RiskDecision(True, "ok", 200.0, 20.0))
    ledger.broker_order("equity", {
        "id": "brk-p2", "ref_id": "ref-p2", "symbol": "AAPL", "state": "filled",
        "quantity": "2", "cumulative_quantity": "2", "updated_at": "2026-12-02T15:00:00+00:00",
        "executions": [{"id": "ex-p2", "quantity": "2", "price": "100.00"}],
    })
    ledger.broker_order("equity", {
        "id": "brk-p2", "ref_id": "ref-p2", "symbol": "AAPL", "state": "cancelled",
        "quantity": "2", "cumulative_quantity": "0", "updated_at": "2026-12-02T15:00:25+00:00",
    })
    assert ledger.intent("ref-p2")["state"] == "filled"
    with ledger.connect() as c:
        p2 = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-p2'").fetchone()[0])
        c2 = c.execute("SELECT COUNT(*) FROM events WHERE kind='order_state_contradiction' AND payload LIKE '%brk-p2%'").fetchone()[0]
    assert p2["state"] == "filled" and p2["cumulative_quantity"] == "2" and c2 >= 1

    # 3. Legitimate partial-fill-then-cancel: 2 of 5 filled (reservation intact), then newer cancelled (reservation 0, exec preserved!)
    i3 = OrderIntent("ref-p3", "YOUR_RH_ACCOUNT_ID", "equity", "NVDA", "buy", 5, 100.0, "open", "momentum", "m1")
    ledger.reserve(i3, RiskDecision(True, "ok", 500.0, 50.0))
    ledger.broker_order("equity", {
        "id": "brk-p3", "ref_id": "ref-p3", "symbol": "NVDA", "state": "partially_filled",
        "quantity": "5", "cumulative_quantity": "2", "updated_at": "2026-12-02T15:00:00+00:00",
        "executions": [{"id": "ex-p3-1", "quantity": "2", "price": "100.00"}],
    })
    assert ledger.intent("ref-p3")["state"] == "partially_filled"
    assert ledger.intent("ref-p3")["cash"] == pytest.approx(500.0)
    assert ledger.intent("ref-p3")["risk"] == pytest.approx(50.0)

    # Duplicate delivery of same partial fill does NOT double-count cumulative_quantity
    ledger.broker_order("equity", {
        "id": "brk-p3", "ref_id": "ref-p3", "symbol": "NVDA", "state": "partially_filled",
        "quantity": "5", "cumulative_quantity": "2", "updated_at": "2026-12-02T15:00:02+00:00",
        "executions": [{"id": "ex-p3-1", "quantity": "2", "price": "100.00"}],
    })
    with ledger.connect() as c:
        p3_mid = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-p3'").fetchone()[0])
    assert p3_mid["cumulative_quantity"] == "2"
    assert len(p3_mid["executions"]) == 1

    # Newer cancelled arrives without executions list -> preserves ex-p3-1, cum_qty=2, releases reservation to 0!
    ledger.broker_order("equity", {
        "id": "brk-p3", "ref_id": "ref-p3", "symbol": "NVDA", "state": "cancelled",
        "quantity": "5", "cumulative_quantity": "0", "updated_at": "2026-12-02T15:00:10+00:00",
    })
    assert ledger.intent("ref-p3")["state"] == "cancelled"
    assert ledger.intent("ref-p3")["cash"] == pytest.approx(0.0)
    assert ledger.intent("ref-p3")["risk"] == pytest.approx(0.0)
    with ledger.connect() as c:
        p3_end = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-p3'").fetchone()[0])
        c3 = c.execute("SELECT COUNT(*) FROM events WHERE kind='order_state_contradiction' AND payload LIKE '%brk-p3%'").fetchone()[0]
    assert p3_end["state"] == "cancelled"
    assert p3_end["cumulative_quantity"] == "2"
    assert len(p3_end["executions"]) == 1 and p3_end["executions"][0]["id"] == "ex-p3-1"
    assert c3 == 0

    # 4. Explicit correction=True permits state override while preserving immutable executions and logging correction
    ledger.broker_order(
        "equity",
        {"id": "brk-p2", "ref_id": "ref-p2", "symbol": "AAPL", "state": "voided"},
        correction=True,
    )
    assert ledger.intent("ref-p2")["state"] == "voided"
    with ledger.connect() as c:
        p2_corr = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-p2'").fetchone()[0])
        corr_ev = c.execute("SELECT COUNT(*) FROM events WHERE kind='order_state_correction' AND payload LIKE '%brk-p2%'").fetchone()[0]
    assert p2_corr["state"] == "voided"
    assert len(p2_corr["executions"]) == 1
    assert corr_ev == 1


# ==============================================================================
# Finding #5 (High - L05/C09): Hard cash floor & fail-closed discovery veto DB + Parity
# ==============================================================================


def test_f5_final_entry_gate_enforces_hard_cash_floor_equity_and_option(tmp_path):
    now = datetime.now(timezone.utc)
    _seed_fresh_discovery_db(tmp_path, now=now)
    ledger = Ledger(tmp_path / "control.db")

    # Exact review counterexample: $300 buy on $5,000 NAV, $3,500 cash & BP, hard_cash_floor_usd=3450
    # Nominal cash_floor_usd=1000 & cash_floor_nav_fraction=0.30 ($1,500) are much lower!
    cfg = _base_cfg(
        cash_floor_usd=1000.0,
        cash_floor_nav_fraction=0.30,
        hard_cash_floor_usd=3450.0,
        hard_cash_floor_nav_fraction=0.30,
        production_risk_fraction=0.02,
        option_risk_fraction=0.10,
        aggregate_risk_fraction=0.25,
        options_loss_fraction=0.25,
    )
    ledger.register_model("m1_eq", "production", {"walk_forward_mean": 0.012, "walk_forward_signals": 120})
    authorize_policy(
        ledger, cfg,
        version="m1_opt", asset="option",
        strategy_id="options_momentum_breakout", reference="TEST-F5", status="production",
    )
    rm = RiskManager(cfg, ledger)

    # 1. Equity $300 buy -> leaves $3,200 < $3,450 -> REJECTED with binding_constraint='hard_cash_floor'!
    eq_intent = OrderIntent(
        "f5-eq-300", cfg["account_number"], "equity", "F", "buy", 30, 10.0, "open",
        "momentum", "m1_eq", planned_loss=30.0, expected_net_profit=15.0, stop_price=9.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=_fresh_quote("F", 9.99, 10.00, now=now),
    )
    acct_base = _fresh_account(now=now, equity=5000.0, cash=3500.0, buying_power=3500.0, options_centric_mode=False)
    d_eq = rm.evaluate(eq_intent, acct_base, now=now)
    assert not d_eq.allowed
    assert d_eq.binding_constraint == "hard_cash_floor"
    assert d_eq.effective_limits["effective_hard_cash_floor_usd"] == pytest.approx(3450.0)

    # Equity $40 buy -> leaves $3,460 >= $3,450 -> ALLOWED!
    eq_small = replace(eq_intent, ref_id="f5-eq-40", quantity=4, planned_loss=4.0, expected_net_profit=2.0)
    d_eq_ok = rm.evaluate(eq_small, acct_base, now=now)
    assert d_eq_ok.allowed, d_eq_ok.reason

    # 2. Option $300 buy under options_centric_mode=False, options_centric_mode=True, AND hostile storm/hint overrides
    opt_q = _fresh_quote(
        "SPY", bid=2.95, ask=3.00, now=now, instrument_id="opt-f5",
        dte=14, theta=-0.01, delta=0.40, spot=500.0, strike_price=500.0, iv=0.25, option_type="call",
    )
    opt_intent = OrderIntent(
        "f5-opt-300", cfg["account_number"], "option", "SPY", "buy", 1, 3.00, "open",
        "options_momentum_breakout", "m1_opt", planned_loss=300.0, maximum_loss=300.0, expected_net_profit=40.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=opt_q, direction="debit",
        legs=({"option_id": "opt-f5", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    for acct_variant in (
        {**acct_base, "options_centric_mode": False},
        {**acct_base, "options_centric_mode": True},
        {**acct_base, "is_perfect_storm": True, "dynamic_continuation_padding_usd": 500.0, "allow_equity_backed_cash_floor": True},
    ):
        d_opt = rm.evaluate(opt_intent, acct_variant, now=now)
        assert not d_opt.allowed
        assert d_opt.binding_constraint == "hard_cash_floor"

    # 3. Direct PortfolioGreekEngine check also enforces hard_cash_floor even in is_perfect_storm!
    eng = PortfolioGreekEngine(cfg)
    greeks = eng.calculate_portfolio_greeks(acct_base)
    ok_g, reason_g, _ = eng.evaluate_greek_admission(
        greeks, opt_intent, {**acct_base, "is_perfect_storm": True, "dynamic_continuation_padding_usd": 500.0}
    )
    assert not ok_g and "hard cash floor" in reason_g.lower()

    # 4. Divergent hard_cash_floor_nav_fraction (0.69 * $5,000 = $3,450) with low hard_cash_floor_usd=$100
    rm_frac = RiskManager({**cfg, "hard_cash_floor_usd": 100.0, "hard_cash_floor_nav_fraction": 0.69}, ledger)
    d_frac = rm_frac.evaluate(eq_intent, acct_base, now=now)
    assert not d_frac.allowed and d_frac.binding_constraint == "hard_cash_floor"


def test_f5_discovery_veto_missing_malformed_stale_fail_closed_opens_permit_closes(tmp_path):
    now = datetime.now(timezone.utc)
    cfg = _base_cfg()
    acct = _fresh_account(
        now=now,
        positions={"AAPL": {"quantity": 5, "sellable": 5, "market_value": 500.0}},
        option_positions={"opt-aapl": {"quantity": 2, "side": "long", "uncommitted_quantity": 2}},
    )
    eq_open = OrderIntent(
        "f5-v-open", cfg["account_number"], "equity", "AAPL", "buy", 1, 100.0, "open",
        "momentum", "m1", planned_loss=5.0, expected_net_profit=2.0, stop_price=95.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=_fresh_quote("AAPL", 99.99, 100.0, now=now),
    )
    eq_close = replace(eq_open, ref_id="f5-v-close", side="sell", effect="close")
    opt_close = OrderIntent(
        "f5-opt-close", cfg["account_number"], "option", "AAPL", "sell", 1, 2.00, "close",
        "protection", "m1", quote=_fresh_quote("AAPL", 1.95, 2.05, now=now, instrument_id="opt-aapl"),
        direction="credit",
        legs=({"option_id": "opt-aapl", "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
    )

    # 1. Missing discovery.db -> opens FAIL CLOSED, closes PERMITTED!
    d_miss = tmp_path / "missing_case"
    d_miss.mkdir()
    l_miss = Ledger(d_miss / "control.db")
    l_miss.register_model("m1", "production", {"walk_forward_mean": 0.012, "walk_forward_signals": 120})
    rm_miss = RiskManager(cfg, l_miss)

    st_miss = check_discovery_veto_status(l_miss.path, "AAPL", now=now, effect="open")
    assert st_miss["available"] is False and st_miss["vetoed"] is True and st_miss["state"] == "missing_store"
    assert check_discovery_veto(l_miss.path, "AAPL", now=now, effect="close") == ""

    dec_open_miss = rm_miss.evaluate(eq_open, acct, now=now)
    assert not dec_open_miss.allowed and dec_open_miss.binding_constraint == "discovery_veto_unavailable"
    assert rm_miss.evaluate(eq_close, acct, now=now).allowed
    assert rm_miss.evaluate(opt_close, acct, now=now).allowed

    # Explicit opt-out flag allows open without discovery.db
    rm_optout = RiskManager({**cfg, "allow_missing_discovery_veto_store": True}, l_miss)
    assert rm_optout.evaluate(eq_open, acct, now=now).allowed

    # 2. Malformed schema (catalysts table missing required columns) -> opens FAIL CLOSED, closes PERMITTED!
    d_bad = tmp_path / "malformed_case"
    d_bad.mkdir()
    l_bad = Ledger(d_bad / "control.db")
    l_bad.register_model("m1", "production", {"walk_forward_mean": 0.012, "walk_forward_signals": 120})
    with sqlite3.connect(d_bad / "discovery.db") as conn:
        conn.execute("CREATE TABLE catalysts (symbol TEXT, kind TEXT)")
        conn.commit()
    st_bad = check_discovery_veto_status(l_bad.path, "AAPL", now=now, effect="open")
    assert st_bad["available"] is False and st_bad["state"] == "malformed_schema"
    rm_bad = RiskManager(cfg, l_bad)
    dec_bad = rm_bad.evaluate(eq_open, acct, now=now)
    assert not dec_bad.allowed and dec_bad.binding_constraint == "discovery_veto_unavailable"
    assert rm_bad.evaluate(eq_close, acct, now=now).allowed
    assert rm_bad.evaluate(opt_close, acct, now=now).allowed

    # 3. Stale discovery.db -> opens FAIL CLOSED, closes PERMITTED!
    d_stale = tmp_path / "stale_case"
    d_stale.mkdir()
    l_stale = Ledger(d_stale / "control.db")
    l_stale.register_model("m1", "production", {"walk_forward_mean": 0.012, "walk_forward_signals": 120})
    _seed_fresh_discovery_db(d_stale, now=now - timedelta(hours=3))
    cfg_stale = {**cfg, "discovery_veto_max_age_seconds": 600}
    st_stale = check_discovery_veto_status(l_stale.path, "AAPL", now=now, effect="open", max_store_age_seconds=600)
    assert st_stale["current"] is False and st_stale["vetoed"] is True and st_stale["state"] == "stale_store"
    rm_stale = RiskManager(cfg_stale, l_stale)
    dec_stale = rm_stale.evaluate(eq_open, acct, now=now)
    assert not dec_stale.allowed and dec_stale.binding_constraint == "discovery_veto_unavailable"
    assert rm_stale.evaluate(eq_close, acct, now=now).allowed
    assert rm_stale.evaluate(opt_close, acct, now=now).allowed

    # 4. Fresh valid discovery.db -> opens PERMITTED!
    _seed_fresh_discovery_db(d_stale, now=now)
    assert rm_stale.evaluate(eq_open, acct, now=now).allowed


def test_f5_environment_parity_pytest_env_set_vs_unset_subprocess(tmp_path):
    """Verify identical discovery-veto & RiskManager behavior with PYTEST_CURRENT_TEST set vs unset."""
    probe = f"""
import json, os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from trading_control.ledger import Ledger
from trading_control.risk import RiskManager, check_discovery_veto_status
from trading_control.types import OrderIntent

root = Path({str(tmp_path)!r})
now = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)
ledger = Ledger(root / 'parity.db')
ledger.register_model('m1', 'production', {{}})
cfg = {{
    'account_number': 'YOUR_RH_ACCOUNT_ID', 'mode': 'live', 'quote_max_age_seconds': 10,
    'option_quote_max_age_seconds': 300, 'account_max_age_seconds': 60,
    'daily_loss_fraction': 0.03, 'weekly_loss_fraction': 0.06, 'drawdown_fraction': 0.15,
    'cash_reserve_fraction': 0.05, 'pilot_risk_fraction': 0.005, 'production_risk_fraction': 0.01,
    'absolute_risk_fraction': 0.02, 'option_risk_fraction': 0.08, 'aggregate_risk_fraction': 0.12,
    'issuer_fraction': 0.20, 'theme_fraction': 0.40, 'options_loss_fraction': 0.15,
    'max_positions': 10,
}}
rm = RiskManager(cfg, ledger)
q = {{'symbol': 'AAPL', 'bid': 99.99, 'ask': 100.0, 'observed_at': now.isoformat(),
      'received_at': now.isoformat(), 'source': 'robinhood', 'synthetic': False}}
acct = {{'account_number': 'YOUR_RH_ACCOUNT_ID', 'complete': True, 'exposure_complete': True,
         'observed_at': now.isoformat(), 'equity': 5000.0, 'cash': 4000.0, 'buying_power': 4000.0,
         'planned_risk': 0.0, 'positions': {{'AAPL': {{'quantity': 5, 'sellable': 5}}}},
         'option_positions': {{}}, 'orders': []}}
open_i = OrderIntent('p-open', 'YOUR_RH_ACCOUNT_ID', 'equity', 'AAPL', 'buy', 1, 100.0, 'open', 'momentum', 'm1',
                     planned_loss=5.0, expected_net_profit=2.0, stop_price=95.0,
                     generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(), quote=q)
close_i = OrderIntent('p-close', 'YOUR_RH_ACCOUNT_ID', 'equity', 'AAPL', 'sell', 1, 99.99, 'close', 'protection', 'm1', quote=q)
d_open = rm.evaluate(open_i, acct, now=now)
d_close = rm.evaluate(close_i, acct, now=now)
st = check_discovery_veto_status(ledger.path, 'AAPL', now=now, effect='open')
print(json.dumps({{
    'open_allowed': d_open.allowed,
    'open_binding': d_open.binding_constraint,
    'open_reason': d_open.reason,
    'close_allowed': d_close.allowed,
    'veto_state': st['state'],
    'veto_available': st['available'],
}}, sort_keys=True))
"""
    env_set = {**os.environ, "PYTEST_CURRENT_TEST": "parity_test_flag", "PYTHONPATH": str(PROJECT_ROOT)}
    env_unset = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env_unset["PYTHONPATH"] = str(PROJECT_ROOT)

    r_set = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env_set, check=True)
    r_unset = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env_unset, check=True)
    out_set = json.loads(r_set.stdout.strip())
    out_unset = json.loads(r_unset.stdout.strip())
    assert out_set == out_unset
    assert out_set["open_allowed"] is False
    assert out_set["open_binding"] == "discovery_veto_unavailable"
    assert out_set["close_allowed"] is True
    assert out_set["veto_state"] == "missing_store"


# ==============================================================================
# Finding #6 (High - L08): Refreshed exit-side price, age & spread slippage guard
# ==============================================================================


def test_f6_fractional_market_exit_slippage_and_emergency_override(tmp_path):
    now = datetime.now(timezone.utc)
    _seed_fresh_discovery_db(tmp_path, now=now)
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg(quote_max_age_seconds=10)

    class _MockBroker:
        def __init__(self):
            self.placed = []

        def call(self, name, args):
            if name.startswith("review"):
                return {"order_checks": {}}
            self.placed.append((name, args))
            return {"order": {"id": f"ord-{len(self.placed)}", "state": "confirmed"}}

    broker = _MockBroker()
    acct = _fresh_account(
        now=now,
        positions={"AAPL": {"quantity": 0.5, "sellable": 0.5, "market_value": 50.0}},
    )
    orig_q = _fresh_quote("AAPL", bid=99.99, ask=100.00, now=now)
    base_exit = OrderIntent(
        "f6-exit-wide",
        cfg["account_number"],
        "equity",
        "AAPL",
        "sell",
        0.5,
        99.99,
        "close",
        "protection",
        market_hours="regular_hours",
        order_type="market",
        allow_fractional_market_residual=True,
        max_slippage_pct=0.02,
        quote=orig_q,
    )
    svc = ExecutionService(cfg, ledger, broker)

    # 1. Exact review counterexample: widening spread $80/$101 -> REJECTED before placement!
    wide_q = _fresh_quote("AAPL", bid=80.00, ask=101.00, now=datetime.now(timezone.utc))
    res_wide = svc.submit(base_exit, acct, refresh_quote=lambda _i, _a: wide_q)
    assert res_wide["state"] == "blocked"
    assert "slippage" in res_wide["reason"].lower()
    assert len(broker.placed) == 0

    # 2. Tight spread with adverse bid move: $95.00/$95.02 (0.02% spread, ~5% bid drop > 2%) -> REJECTED!
    tight_adverse_q = _fresh_quote("AAPL", bid=95.00, ask=95.02, now=datetime.now(timezone.utc))
    res_tight = svc.submit(replace(base_exit, ref_id="f6-exit-tight"), acct, refresh_quote=lambda _i, _a: tight_adverse_q)
    assert res_tight["state"] == "blocked"
    assert "slippage" in res_tight["reason"].lower() or "bid" in res_tight["reason"].lower()
    assert len(broker.placed) == 0

    # 3. Stale refreshed quote MUST be rejected EVEN with emergency_exit_authorized=True!
    stale_q = _fresh_quote("AAPL", bid=99.90, ask=100.00, now=datetime.now(timezone.utc) - timedelta(seconds=90))
    emg_stale = replace(
        base_exit,
        ref_id="f6-exit-stale",
        emergency_exit_authorized=True,
        emergency_exit_reason="hard_stop_emergency",
    )
    res_stale = svc.submit(emg_stale, acct, refresh_quote=lambda _i, _a: stale_q)
    assert res_stale["state"] == "blocked"
    assert "stale" in res_stale["reason"].lower()
    assert len(broker.placed) == 0

    # 4. Within 2% slippage ($99.00/$99.05 -> 0.99% bid drop, 0.05% spread) -> PLACED cleanly!
    ok_q = _fresh_quote("AAPL", bid=99.00, ask=99.05, now=datetime.now(timezone.utc))
    res_ok = svc.submit(replace(base_exit, ref_id="f6-exit-ok"), acct, refresh_quote=lambda _i, _a: ok_q)
    assert res_ok["state"] == "confirmed", res_ok
    assert len(broker.placed) == 1
    ledger.update_intent("f6-exit-ok", "filled")

    # 5. Separately authorized emergency exit at $80/$101 -> PROCEEDS & persists emergency_slippage_override audit event!
    emg_wide = replace(
        base_exit,
        ref_id="f6-exit-emg-wide",
        emergency_exit_authorized=True,
        emergency_exit_reason="catastrophe_stop_liquidation",
    )
    res_emg = svc.submit(emg_wide, acct, refresh_quote=lambda _i, _a: _fresh_quote("AAPL", bid=80.00, ask=101.00))
    assert res_emg["state"] == "confirmed", res_emg
    assert res_emg.get("emergency_slippage_override") is True
    assert len(broker.placed) == 2
    ledger.update_intent("f6-exit-emg-wide", "filled")

    with ledger.connect() as c:
        emg_rows = c.execute(
            "SELECT payload FROM events WHERE kind='emergency_slippage_override' AND event_id LIKE '%f6-exit-emg-wide%'"
        ).fetchall()
    assert len(emg_rows) == 1
    ev_pay = json.loads(emg_rows[0][0])
    assert ev_pay["reference_price"] == pytest.approx(99.99)
    assert ev_pay["refreshed_bid"] == pytest.approx(80.00)
    assert ev_pay["refreshed_ask"] == pytest.approx(101.00)
    assert ev_pay["refreshed_spread_pct"] > 0.20
    assert ev_pay["exit_slippage_pct"] > 0.19
    assert ev_pay["max_slippage_pct"] == pytest.approx(0.02)
    assert ev_pay["emergency_exit_reason"] == "catastrophe_stop_liquidation"

    # 6. Separately authorized emergency exit at tight adverse bid $95/$95.02 -> PROCEEDS & logs audit event!
    emg_tight = replace(
        base_exit,
        ref_id="f6-exit-emg-tight",
        emergency_exit_authorized=True,
        emergency_exit_reason="broker_risk_flatten",
    )
    res_emg2 = svc.submit(emg_tight, acct, refresh_quote=lambda _i, _a: _fresh_quote("AAPL", bid=95.00, ask=95.02))
    assert res_emg2["state"] == "confirmed", res_emg2
    assert res_emg2.get("emergency_slippage_override") is True
    with ledger.connect() as c:
        emg_rows2 = c.execute(
            "SELECT payload FROM events WHERE kind='emergency_slippage_override' AND event_id LIKE '%f6-exit-emg-tight%'"
        ).fetchall()
    assert len(emg_rows2) == 1
    assert json.loads(emg_rows2[0][0])["emergency_exit_reason"] == "broker_risk_flatten"



# ==============================================================================
# Cycle 2 Wave D1 Regressions (Board #54/#55):
#   1. Unmanifested `{}`-report bypass & `themes` risk binding (Finding #2 HIGH)
#   2. Container types (`themes`, symbol lists) & `tenor_prohibited_dte <= tenor_min_dte` (Finding #3 HIGH)
#   3. Non-empty mismatched-ID list -> unavailable (`mismatched_order_id`) (Finding #1 LOW/MED)
#   4. Multi-leg debit notional floor `max(planned_loss, limit_price * 100 * qty)` (Finding #5 LOW)
# ==============================================================================


def test_d1_unmanifested_empty_report_blocked_and_themes_bound_in_risk_hash(tmp_path):
    now = datetime.now(timezone.utc)
    _seed_fresh_discovery_db(tmp_path, now=now)
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg(
        themes={"SPY": "broad_index_etf", "AAPL": "cloud_megacap"},
        hard_cash_floor_usd=1000.0,
        hard_cash_floor_nav_fraction=0.30,
    )
    rm = RiskManager(cfg, ledger)
    acct = _fresh_account(now=now, equity=5000.0, cash=4000.0, buying_power=4000.0)

    opt_q = _fresh_quote(
        "SPY", bid=1.45, ask=1.50, now=now, instrument_id="opt-d1",
        dte=14, theta=-0.01, delta=0.40, spot=500.0, strike_price=500.0, iv=0.25, option_type="call",
    )
    opt_intent = OrderIntent(
        "d1-opt-1", cfg["account_number"], "option", "SPY", "buy", 1, 1.50, "open",
        "options_momentum_breakout", "m_empty_opt",
        planned_loss=150.0, maximum_loss=150.0, expected_net_profit=25.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=opt_q, direction="debit",
        legs=({"option_id": "opt-d1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    eq_intent = OrderIntent(
        "d1-eq-1", cfg["account_number"], "equity", "F", "buy", 5, 10.0, "open",
        "momentum", "m_empty_eq",
        planned_loss=5.0, expected_net_profit=2.0, stop_price=9.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=_fresh_quote("F", 9.99, 10.00, now=now),
    )

    # 1. Empty `{}` report MUST fail closed for BOTH production and pilot across options AND equities!
    for st in ("production", "pilot"):
        ledger.register_model("m_empty_opt", st, {})
        d_o = rm.evaluate(opt_intent, acct, now=now)
        assert not d_o.allowed and d_o.binding_constraint == "policy_manifest_missing"

        ledger.register_model("m_empty_eq", st, {})
        d_e = rm.evaluate(eq_intent, acct, now=now)
        assert not d_e.allowed and d_e.binding_constraint == "model_authorization"

    # 2. Option row with v1 manifest (no manifest_version >= 2) -> rejected!
    m_v2 = compute_policy_manifest(cfg, asset="option", strategy_id="options_momentum_breakout", version="m_v1_opt")
    m_v1 = {k: v for k, v in m_v2.items() if k != "manifest_version"}
    ledger.register_model(
        "m_v1_opt", "production",
        {"policy_manifest": m_v1, "operator_authorized": True, "authorized_at": now.isoformat(), "authorization_digest": "deadbeef"},
    )
    d_v1 = rm.evaluate(replace(opt_intent, model_version="m_v1_opt"), acct, now=now)
    assert not d_v1.allowed and d_v1.binding_constraint == "policy_manifest_version"

    # 3. Option row with v2 manifest but operator_authorized None/False or missing digest -> rejected!
    for bad_auth in (
        {"policy_manifest": m_v2},
        {"policy_manifest": m_v2, "operator_authorized": None},
        {"policy_manifest": m_v2, "operator_authorized": False},
        {"policy_manifest": m_v2, "operator_authorized": True, "authorized_at": now.isoformat()},
    ):
        ledger.register_model("m_unauth_opt", "production", bad_auth)
        d_ua = rm.evaluate(replace(opt_intent, model_version="m_unauth_opt"), acct, now=now)
        assert not d_ua.allowed and d_ua.binding_constraint == "model_authorization"

    # 4. Equity with insufficient/negative forward evidence -> rejected; real measured live-shape evidence -> admitted!
    ledger.register_model("m_eq_weak", "pilot", {"walk_forward_mean": 0.01, "walk_forward_signals": 5})
    assert not rm.evaluate(replace(eq_intent, model_version="m_eq_weak"), acct, now=now).allowed
    ledger.register_model("m_eq_neg", "pilot", {"walk_forward_mean": -0.01, "walk_forward_signals": 100})
    assert not rm.evaluate(replace(eq_intent, model_version="m_eq_neg"), acct, now=now).allowed
    ledger.register_model(
        "m_eq_live_shape", "pilot",
        {"kind": "orthogonal_ridge_logistic_10d", "walk_forward_mean_net_return": 0.007534, "walk_forward_signals": 768},
    )
    assert rm.evaluate(replace(eq_intent, model_version="m_eq_live_shape"), acct, now=now).allowed

    # 5. Equity with require_policy_manifest=True also demands full v2 manifest + operator_authorized + digest
    rm_strict_eq = RiskManager({**cfg, "require_policy_manifest": True}, ledger)
    d_strict = rm_strict_eq.evaluate(replace(eq_intent, model_version="m_eq_live_shape"), acct, now=now)
    assert not d_strict.allowed and d_strict.binding_constraint == "policy_manifest_missing"

    # 6. Properly authorized option passes, then mutating `themes` invalidates risk_policy_hash!
    authorize_policy(
        ledger, cfg,
        version="m_auth_opt", asset="option",
        strategy_id="options_momentum_breakout", reference="D1-AUTH", status="production",
    )
    assert rm.evaluate(replace(opt_intent, model_version="m_auth_opt"), acct, now=now).allowed

    rm_theme_drift = RiskManager({**cfg, "themes": {"SPY": "reclassified_theme", "AAPL": "cloud_megacap"}}, ledger)
    d_td = rm_theme_drift.evaluate(replace(opt_intent, model_version="m_auth_opt"), acct, now=now)
    assert not d_td.allowed and d_td.binding_constraint == "risk_policy_hash"


def test_d1_validate_control_config_containers_and_tenor_prohibited_le_min(tmp_path):
    now = datetime.now(timezone.utc)
    _seed_fresh_discovery_db(tmp_path, now=now)
    ledger = Ledger(tmp_path / "control.db")
    cfg_lkg = _base_cfg(
        themes={"SPY": "broad_index_etf"},
        symbols=["SPY", "AAPL"],
        options_core_universe=["SPY", "AAPL"],
        safe_haven_treasury_symbols=["TLT"],
        pre_holiday_high_beta_symbols=["MARA"],
        tenor_prohibited_dte=4,
        tenor_min_dte=7,
        tenor_max_dte=35,
    )
    h_lkg = compute_config_hash(cfg_lkg)

    class _DummyBroker:
        def call(self, name, args):
            return {"order_checks": {}} if name.startswith("review") else {"order": {"id": "o1", "state": "confirmed"}}

    exec_svc = ExecutionService(cfg_lkg, ledger, _DummyBroker())

    invalid_container_and_tenor_cases = [
        {"themes": "not-a-dict"},
        {"themes": 123},
        {"themes": ["SPY"]},
        {"themes": None},
        {"themes": {"": "broad_index_etf"}},
        {"themes": {"SPY": 123}},
        {"themes": {"SPY": ""}},
        {"symbols": "SPY"},
        {"symbols": 123},
        {"symbols": None},
        {"symbols": [123]},
        {"symbols": [""]},
        {"options_core_universe": "SPY"},
        {"options_core_universe": ["SPY", 99]},
        {"safe_haven_treasury_symbols": "TLT"},
        {"pre_holiday_high_beta_symbols": 42},
        {"tenor_prohibited_dte": 10, "tenor_min_dte": 7},
    ]
    for bad in invalid_container_and_tenor_cases:
        cand = {**cfg_lkg, **bad}
        with pytest.raises(ValueError):
            validate_control_config(cand)
        with pytest.raises(ValueError):
            exec_svc.reload_config(cand)
        # Verify LKG state across all views remains 100% untouched!
        assert exec_svc.config_hash == h_lkg
        assert exec_svc.risk.config_hash == h_lkg
        assert exec_svc.risk.greek_engine.config_hash == h_lkg
        assert isinstance(exec_svc.config["themes"], dict)


def test_d1_broker_lookup_nonempty_mismatched_id_list_is_unavailable(tmp_path):
    creds = tmp_path / "creds.json"
    creds.write_text(json.dumps({"accessToken": "tok", "serverUrl": "https://agent.robinhood.com/mcp/trading"}))
    b = Broker(creds, allow_writes=False)
    try:
        b.schemas = {
            "get_equity_order": {
                "inputSchema": {
                    "properties": {"account_number": {"type": "string"}, "order_id": {"type": "string"}},
                    "required": ["order_id"],
                }
            }
        }
        # Non-empty list with only wrong IDs -> status='unavailable', reason='mismatched_order_id'
        b.call = lambda _n, _a: {
            "orders": [{"id": "ord-WRONG-1", "account_number": "YOUR_RH_ACCOUNT_ID", "state": "filled"}]
        }
        res = b.lookup_order_by_id("equity", "ord-TARGET", account_number="YOUR_RH_ACCOUNT_ID")
        assert res["status"] == "unavailable"
        assert res["order"] is None
        assert res["reason"] == "mismatched_order_id"
        with pytest.raises(BrokerError, match="mismatched_order_id"):
            b.get_order_by_id("equity", "ord-TARGET", account_number="YOUR_RH_ACCOUNT_ID")

        # Empty list [] -> status='absent'
        b.call = lambda _n, _a: {"orders": []}
        res_empty = b.lookup_order_by_id("equity", "ord-TARGET", account_number="YOUR_RH_ACCOUNT_ID")
        assert res_empty["status"] == "absent"
        assert b.get_order_by_id("equity", "ord-TARGET", account_number="YOUR_RH_ACCOUNT_ID") is None
    finally:
        b.close()


def test_d1_multileg_debit_enforces_limit_price_notional_floor(tmp_path):
    now = datetime.now(timezone.utc)
    _seed_fresh_discovery_db(tmp_path, now=now)
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg(
        hard_cash_floor_usd=3450.0,
        hard_cash_floor_nav_fraction=0.30,
        option_risk_fraction=0.10,
        aggregate_risk_fraction=0.25,
        options_loss_fraction=0.25,
    )
    authorize_policy(
        ledger, cfg,
        version="opt_spread_v1", asset="option",
        strategy_id="options_momentum_breakout", reference="D1-SPREAD", status="production",
    )
    rm = RiskManager(cfg, ledger)
    acct = _fresh_account(now=now, equity=5000.0, cash=3500.0, buying_power=3500.0)
    q = _fresh_quote(
        "SPY", bid=4.90, ask=5.00, now=now, instrument_id="opt-leg-1",
        dte=14, theta=-0.01, delta=0.35, spot=500.0, strike_price=500.0, iv=0.25, option_type="call",
    )

    # Multi-leg debit with 2 contracts @ $5.00 = $1,000 real debit, but caller understates planned_loss=$10!
    # Must compute cash = loss = max(10.0, 5.00 * 100 * 2) = $1,000 -> rejected by hard_cash_floor ($3,500 - $1,000 < $3,450)!
    understated_spread = OrderIntent(
        "d1-spread-big", cfg["account_number"], "option", "SPY", "buy", 2, 5.00, "open",
        "options_momentum_breakout", "opt_spread_v1",
        planned_loss=10.0, maximum_loss=10.0, expected_net_profit=50.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=q, direction="debit",
        legs=(
            {"option_id": "opt-leg-1", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},
            {"option_id": "opt-leg-2", "side": "sell", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},
        ),
    )
    d_big = rm.evaluate(understated_spread, acct, now=now)
    assert not d_big.allowed
    assert d_big.binding_constraint == "hard_cash_floor"

    # Small multi-leg debit (1 contract @ $0.40 = $40, understated planned_loss=$1) reserves full $40 cash & risk!
    acct_plenty = _fresh_account(now=now, equity=5000.0, cash=4000.0, buying_power=4000.0)
    small_spread = replace(
        understated_spread,
        ref_id="d1-spread-small",
        quantity=1,
        limit_price=0.40,
        planned_loss=1.0,
        maximum_loss=1.0,
        expected_net_profit=10.0,
        quote=_fresh_quote(
            "SPY", bid=0.38, ask=0.40, now=now, instrument_id="opt-leg-1",
            dte=14, theta=-0.005, delta=0.15, spot=500.0, strike_price=520.0, iv=0.25, option_type="call",
        ),
    )
    d_small = rm.evaluate(small_spread, acct_plenty, now=now)
    assert d_small.allowed, d_small.reason
    assert d_small.cash_reservation == pytest.approx(40.0)
    assert d_small.risk_reservation == pytest.approx(40.0)
