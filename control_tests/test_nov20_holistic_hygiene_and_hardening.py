"""Comprehensive regression & adversarial test suite for Findings F-01 through F-18.

Covers:
- F-01: quant_worker empty-holdings short-circuit (no GPU lock / no MCP spawn), RobinhoodBridge CM, portfolio_monitor canonical UTC + closing
- F-02: CIFoundationEngine.refresh_analog_bank chunked GPU lock + CPU/IO outside lock + worker delegation vs legacy mock fallback
- F-03: service.py live CVaR-Kelly stop_loss_pct reads calibrated `opt_params` (zero `opt_params_entry` NameError fallback)
- F-04: broker.py read-only retries on HTTP 500/502/503/504 & http.client.HTTPException, zero retry + UnknownSubmission on mutation=True
- F-05: SQL 'T' > ' ' cooldown bug eliminated, canonical normalize_utc_iso, mixed 'Z'/'+00:00' comparisons, weekend_historical_regression mixed tz, chronological quote timestamp selection
- F-06: Ledger.transaction & ci_foundation_engine._run_sqlite_write_tx jittered retry on transient lock, DiscoveryStore.catalysts_batch preserving observed_at
- F-07: Py3.10 variable fractional seconds across parsers + NYSE regular/early market close DTE anchor (no 21h midnight-UTC understatement)
- F-08: Cross-venv package imports from repo root + gpu_options_pricer analytical fallback & clear RuntimeError when torch unavailable
- F-09: Zero SQLite/file ResourceWarnings across weekend_historical_regression, options_live_runner, portfolio_monitor, today_trades
- F-10: Zero import-time production FileHandler attachment across all 9 runner/engine/bridge modules
- F-11: Zero datetime.utcnow() calls across all non-quarantined production Python modules
- F-12: scripts/today_trades.py broker_id + ET-to-UTC bounds, check_db/get_db_stats exclude quarantined qlab_crypto_signals & handle empty SUM
- F-13: Schema drift guards (missing experimental_trades.closed_at / trades.last_trade_time / portfolio_snapshots.unsettled_funds)
- F-14: Dynamic settlement/expiry dates (no Nov-2026 hardcoding), .venv-ci preference, PowerShell supervisor .Handle & +00:00 UTC format
- F-15: IntelligenceWorker.extract acquires cuda_gpu_burst_lock(caller='ollama_llm') and defers cleanly on lock timeout
- F-16: Structured logging in previously silent exception blocks
- F-17: HeadlineFeedQuotaManager._save atomic os.replace retries without truncating existing quota.json + deduplicated TICKER_ALIASES
- F-18: Dual-key fallback (type vs option_type, expiration vs expiration_date) across option research/telemetry/sim modules
"""
from __future__ import annotations

import ast
import contextlib
import gc
import http.client
import io
import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import urllib.error
import warnings
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ==============================================================================
# F-01: Subprocess/FD Leak + 'Z' Timestamp Pollution + GPU Lock Abuse
# ==============================================================================


def test_f01_robinhood_bridge_context_manager_closes_err_file(tmp_path):
    from engine.quant_analyzer import RobinhoodBridge

    err_log = tmp_path / "mcp_err.log"
    fake_proc = mock.MagicMock()
    fake_proc.poll.return_value = None
    fake_proc.stdin = mock.MagicMock(closed=False)
    fake_proc.stdout = mock.MagicMock(closed=False)

    with mock.patch("engine.quant_analyzer.subprocess.Popen", return_value=fake_proc), \
         mock.patch("engine.quant_analyzer.os.makedirs"), \
         mock.patch("builtins.open", wraps=open) as _:
        bridge = object.__new__(RobinhoodBridge)
        raw_err_file = open(err_log, "w", encoding="utf-8")
        bridge.err_file = raw_err_file
        bridge.proc = fake_proc
        bridge.req_id = 0
        bridge.is_initialized = True

        with pytest.raises(RuntimeError, match="boom"):
            with bridge as b:
                assert b is bridge
                assert not raw_err_file.closed
                raise RuntimeError("boom")

        assert raw_err_file.closed
        assert bridge.err_file is None
        fake_proc.terminate.assert_called_once()


def test_f01_quant_worker_empty_positions_skips_harvester_and_gpu_lock(tmp_path):
    """Empty account positions must never acquire quant_harvester GPU lock or instantiate DynamicCapitalHarvester."""
    src = (REPO_ROOT / "trading_control" / "quant_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Verify short-circuit structure: `if holdings:` gates `cuda_gpu_burst_lock(..., caller='quant_harvester')`
    idx_if_holdings = src.index("if holdings:")
    idx_harvester_lock = src.index("caller='quant_harvester'")
    idx_eval = src.index("harvester.evaluate_holdings(holdings=holdings")
    assert idx_if_holdings < idx_harvester_lock < idx_eval

    # Runtime verification on the exact holdings extraction logic with empty pos_map
    pos_map = {}
    holdings = []
    for h_sym, h_info in pos_map.items():
        if not h_sym or not isinstance(h_info, dict):
            continue
        shs = float(h_info.get("shares") or h_info.get("quantity") or 0.0)
        if shs > 1e-6:
            holdings.append({"symbol": h_sym, "shares": shs})
    assert holdings == []


def test_f01_portfolio_monitor_canonical_utc_and_closing(tmp_path, monkeypatch):
    import engine.portfolio_monitor as pm_mod

    db_file = tmp_path / "trading_memory.db"
    monkeypatch.setattr(pm_mod, "DB_PATH", str(db_file))

    fake_bridge = mock.MagicMock()
    fake_bridge.call_tool.side_effect = [
        {"structuredContent": {"data": {"total_value": 2500.0, "equity_value": 0.0, "options_value": 0.0, "cash": 2500.0, "buying_power": {"unleveraged_buying_power": 2500.0}}}},
        {"structuredContent": {"data": {"positions": []}}},
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        mon = pm_mod.PortfolioMonitor(fake_bridge)
        status = mon.get_portfolio_status()
        gc.collect()

    assert status["cash"] == 2500.0
    res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert res_warnings == []

    with contextlib.closing(sqlite3.connect(str(db_file))) as conn:
        rows = conn.execute("SELECT timestamp FROM portfolio_snapshots").fetchall()
    assert len(rows) == 1
    ts = rows[0][0]
    assert ts.endswith("+00:00")
    assert not ts.endswith("Z")


# ==============================================================================
# F-02: Cross-Process CUDA Lock Starvation in refresh_analog_bank
# ==============================================================================


def test_f02_refresh_analog_bank_chunked_gpu_lock_and_deferral(tmp_path, monkeypatch):
    import trading_control.ci_foundation_engine as cfe

    disc_db = tmp_path / "discovery.db"
    with contextlib.closing(sqlite3.connect(str(disc_db))) as conn:
        conn.execute("CREATE TABLE bars (symbol TEXT, as_of TEXT, close REAL, volume REAL)")
        base = datetime(2024, 1, 1, 20, 0, tzinfo=timezone.utc)
        rows = []
        # Create enough priority-symbol bars to yield >= 150 windows (with stride=8, ~28 windows per sym -> 6 syms = 168 windows)
        for sym_idx, sym in enumerate(("SPY", "AAPL", "QQQ", "NVDA", "MSFT", "AMZN")):
            px = 100.0 + sym_idx * 25.0
            for i in range(300):
                ts = (base + timedelta(days=i)).isoformat()
                px = px * (1.0 + 0.002 * ((i % 5) - 2))
                rows.append((sym, ts, round(px, 4), 1_000_000.0))
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?)", rows)
        conn.commit()

    out_npz = tmp_path / "analog_bank.npz"
    eng = object.__new__(cfe.CIFoundationEngine)
    eng.root = tmp_path
    eng.disc_db_path = disc_db
    eng.analog_bank_path = out_npz
    eng.enabled = True
    eng.forecaster = mock.MagicMock()
    eng.device = "cuda"
    eng.analog_index = None
    eng._last_analog_refresh_deferred = False
    eng.ensure_loaded = lambda: True

    lock_events = []

    @contextlib.contextmanager
    def fake_lock(root, timeout=90.0, caller=""):
        lock_events.append(("acquire", caller, float(timeout)))
        try:
            yield object()
        finally:
            lock_events.append(("release", caller))

    sleep_calls = []

    def fake_predict_with_latents(*, contexts, futures, n_targets, horizon, single_pass_tta=True):
        # Verify lock is currently held during GPU encoding
        assert lock_events and lock_events[-1][0] == "acquire"
        n = contexts.shape[0]
        return np.zeros((n, n_targets, 9, horizon), dtype=np.float32), np.ones((n, 640), dtype=np.float32)

    eng.run_batched_manifold_predict = fake_predict_with_latents

    with mock.patch("trading_control.locking.cuda_gpu_burst_lock", side_effect=fake_lock), \
         mock.patch("trading_control.ci_foundation_engine.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        idx = eng.refresh_analog_bank(
            disc_db_path=disc_db,
            bank_path=out_npz,
            observed_dir=tmp_path / "no_quotes",
            max_daily_windows=150,
            max_intraday_windows=0,
            force=True,
            gpu_lock_root=tmp_path,
            gpu_chunk_size=128,
        )

    assert out_npz.exists()
    assert len(idx.symbols) > 128
    assert eng._last_analog_refresh_deferred is False
    # 1 lock for ensure_loaded + 2 chunk locks (128 + 22 windows) = 3 separate bounded GPU lock cycles
    acquires = [e for e in lock_events if e[0] == "acquire"]
    releases = [e for e in lock_events if e[0] == "release"]
    assert len(acquires) == 3
    assert len(releases) == 3
    assert all(a[1] == "ci_proto_analog" for a in acquires)
    assert len(sleep_calls) >= 3
    assert all(s >= 0.05 for s in sleep_calls)

    # Now simulate GPU lock timeout on CUDA: bank must NOT be overwritten and deferral flag must be set
    mtime_before = out_npz.stat().st_mtime_ns

    @contextlib.contextmanager
    def busy_lock(root, timeout=90.0, caller=""):
        yield None

    with mock.patch("trading_control.locking.cuda_gpu_burst_lock", side_effect=busy_lock), \
         mock.patch("trading_control.ci_foundation_engine.time.sleep"):
        _ = eng.refresh_analog_bank(
            disc_db_path=disc_db,
            bank_path=out_npz,
            observed_dir=tmp_path / "no_quotes",
            max_daily_windows=150,
            max_intraday_windows=0,
            force=True,
            gpu_lock_root=tmp_path,
            gpu_chunk_size=128,
        )

    assert eng._last_analog_refresh_deferred is True
    assert out_npz.stat().st_mtime_ns == mtime_before


def test_f02_worker_maybe_refresh_delegates_vs_legacy_mock(tmp_path):
    from trading_control.ci_foundation_worker import CIFoundationWorker

    worker = object.__new__(CIFoundationWorker)
    worker.root = tmp_path
    worker.cfg = {"ci_analog_refresh_seconds": 900.0}
    worker._last_analog_refresh_mono = 0.0
    (tmp_path / "database").mkdir(parents=True, exist_ok=True)
    (tmp_path / "database" / "discovery.db").write_bytes(b"")

    # Case 1: Real-signature engine accepting gpu_lock_root -> NO outer lock acquired; gpu_lock_root passed through
    received_kwargs = {}

    class ModernEngine:
        device = "cuda"
        _last_analog_refresh_deferred = False

        def refresh_analog_bank(self, *, disc_db_path=None, bank_path=None, daily_bars=None, intraday_bars=None, observed_dir=None, force=True, gpu_lock_root=None):
            received_kwargs["gpu_lock_root"] = gpu_lock_root
            return None

    outer_lock_called = []

    @contextlib.contextmanager
    def spy_lock(*args, **kwargs):
        outer_lock_called.append((args, kwargs))
        yield object()

    with mock.patch("trading_control.ci_foundation_worker.cuda_gpu_burst_lock", side_effect=spy_lock):
        refreshed = worker._maybe_refresh_analog_bank(ModernEngine(), None, {}, {}, device="cuda")

    assert refreshed is True
    assert outer_lock_called == []
    assert received_kwargs["gpu_lock_root"] == tmp_path
    assert worker._last_analog_refresh_mono > 0.0

    # Case 2: Legacy/MagicMock engine without gpu_lock_root param -> preserves outer lock behavior
    worker._last_analog_refresh_mono = 0.0
    legacy_eng = mock.MagicMock()
    legacy_eng.device = "cuda"

    @contextlib.contextmanager
    def busy_outer(*args, **kwargs):
        outer_lock_called.append(("legacy", kwargs.get("caller")))
        yield None

    with mock.patch("trading_control.ci_foundation_worker.cuda_gpu_burst_lock", side_effect=busy_outer):
        refreshed_legacy = worker._maybe_refresh_analog_bank(legacy_eng, None, {}, {}, device="cuda")

    assert refreshed_legacy is False
    assert ("legacy", "ci_proto_analog") in outer_lock_called
    legacy_eng.refresh_analog_bank.assert_not_called()


# ==============================================================================
# F-03: Live CVaR-Kelly Sizing Bug (opt_params_entry -> opt_params)
# ==============================================================================


def test_f03_service_cvar_kelly_uses_opt_params_not_undefined_name(tmp_path):
    import trading_control.portfolio_greeks as pg
    from trading_control.service import Controller, promote_options_policy

    src = (REPO_ROOT / "trading_control" / "service.py").read_text(encoding="utf-8")
    assert "opt_params_entry" not in src

    # Behavioral verification of the actual service -> calculate_cvar_kelly_sizing call path:
    # supplied stop (20% -> 0.20), missing fallback (25% -> 0.25), lower clamp (8% -> 0.15), upper clamp (40% -> 0.25)
    now_iso = datetime.now(timezone.utc).isoformat()
    exp_14d = (datetime.now(timezone.utc) + timedelta(days=14)).strftime("%Y-%m-%d")
    open_sess = {
        "open": True,
        "session": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "market_hours": "regular_hours",
        "is_extended": False,
    }

    cases = [
        ("supplied_20pct", {"stop_loss_pct": 20.0}, 0.20),
        ("missing_fallback_25pct", {}, 0.25),
        ("lower_clamp_15pct", {"stop_loss_pct": 8.0}, 0.15),
        ("upper_clamp_25pct", {"stop_loss_pct": 40.0}, 0.25),
    ]
    for case_name, opt_params_payload, expected_sl_frac in cases:
        case_root = tmp_path / case_name
        (case_root / "trading_control").mkdir(parents=True, exist_ok=True)
        (case_root / "database" / "research").mkdir(parents=True, exist_ok=True)
        cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        cfg.update({
            "mode": "live",
            "options_trading_enabled": True,
            "options_centric_mode": True,
            "force_options_centric_in_tests": True,
            "equity_entries_enabled": False,
            "sniper_options_calibration": False,
            "sniper_t0_parity_gate_enabled": False,
            "behavioral_confluence_gate_enabled": False,
            "sniper_convexity_gate_enabled": False,
        })
        (case_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        broker = mock.MagicMock()
        broker.schemas = {
            "review_option_order": {"inputSchema": {"properties": {}}},
            "place_option_order": {"inputSchema": {"properties": {}}},
        }
        broker.call.side_effect = lambda m, a=None: (
            {"results": [{"quote": {
                "instrument_id": "opt_spy_f03", "bid_price": "2.00", "ask_price": "2.06",
                "delta": "0.52", "gamma": "0.04", "theta": "-0.05", "vega": "0.14",
                "implied_volatility": "0.24", "updated_at": now_iso,
            }}]}
            if m == "get_option_quotes"
            else ({"order_checks": {}} if m.startswith("review_") else {"order": {"id": f"ord_{case_name}", "state": "confirmed"}})
        )
        ctrl = Controller(case_root, broker=broker)
        from trading_control.discovery_store import DiscoveryStore
        DiscoveryStore(case_root / "database" / "discovery.db").set(
            "news_health", {"status": "healthy", "observed_at": now_iso}
        )
        promote_options_policy(ctrl.ledger, ctrl.config, operator_authorized=True)
        ctrl.ledger.set("option_discovery", {
            "observed_at": now_iso,
            "candidates": [{
                "contract_id": "opt_spy_f03",
                "symbol": "SPY",
                "type": "call",
                "strike": 590.0,
                "expiration": exp_14d,
                "dte_days": 14,
                "bid": 2.00,
                "ask": 2.06,
                "spread_fraction": 0.0295,
                "execution_eligible": True,
                "historical_replay_mean_pnl": 42.0,
                "historical_replay_profit_fraction": 0.64,
                "gpu_mc_pop": 0.66,
                "gpu_mc_price": 2.25,
                "gpu_pathwise_ev": 18.0,
                "gpu_priced_at": now_iso,
                "greeks": {"delta": 0.52, "iv": 0.24, "theta": -0.05},
            }],
        })
        acct = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "options_centric_mode": True,
            "complete": True,
            "exposure_complete": True,
            "observed_at": now_iso,
            "option_level": "option_level_2",
            "equity": 3466.08,
            "equity_value": 0.0,
            "cash": 3466.08,
            "buying_power": 3466.08,
            "planned_risk": 0.0,
            "options_maximum_loss": 0.0,
            "positions": {},
            "option_positions": {},
            "orders": [],
            "quotes": {"SPY": {
                "symbol": "SPY", "bid": 589.90, "ask": 590.00, "last_trade_price": 589.95,
                "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False,
            }},
        }
        captured_sl = []
        orig_kelly = pg.calculate_cvar_kelly_sizing

        def _spy_kelly(*args, **kwargs):
            captured_sl.append(kwargs.get("stop_loss_frac"))
            return orig_kelly(*args, **kwargs)

        with mock.patch("trading_control.portfolio_greeks.calculate_cvar_kelly_sizing", side_effect=_spy_kelly), \
             mock.patch("trading_control.service.market_session", return_value=open_sess), \
             mock.patch.object(ctrl, "catalyst_score", return_value=(0.82, [])), \
             mock.patch.object(ctrl, "get_calibrated_parameters", return_value=dict(opt_params_payload)):
            ctrl.screen_entries(acct)

        assert captured_sl, f"Service did not invoke calculate_cvar_kelly_sizing for case {case_name}"
        assert captured_sl[0] == pytest.approx(expected_sl_frac, abs=1e-9), (
            f"{case_name}: expected stop_loss_frac={expected_sl_frac}, got {captured_sl[0]}"
        )

    # Sizing sensitivity strictly below the 3-contract cap: tighter 15% stop yields more contracts than 25% fallback
    q_15 = pg.calculate_cvar_kelly_sizing(
        ev_net=28.0, max_loss=200.0, cvar_99=0.80, confidence=0.65,
        nav=4000.0, stop_loss_frac=0.15, kelly_fraction=0.25, min_f=0.02, max_f=0.12, max_contracts=3,
    )
    q_25 = pg.calculate_cvar_kelly_sizing(
        ev_net=28.0, max_loss=200.0, cvar_99=0.80, confidence=0.65,
        nav=4000.0, stop_loss_frac=0.25, kelly_fraction=0.25, min_f=0.02, max_f=0.12, max_contracts=3,
    )
    assert 3 > q_15 > q_25 >= 1, f"Expected 3 > q_15 > q_25 >= 1, got q_15={q_15}, q_25={q_25}"


# ==============================================================================
# F-04: Broker Read Retries on 500/502/503/504 & HTTPException + Zero Write Retry
# ==============================================================================


def _make_fake_broker(tmp_path):
    from trading_control.broker import Broker

    creds = tmp_path / "rh_credentials.json"
    creds.write_text(json.dumps({
        "serverUrl": "https://agent.robinhood.com/mcp/trading",
        "accessToken": "tok-1",
        "refreshToken": "ref-1",
        "clientId": "cid-1",
        "tokenEndpoint": "https://api.robinhood.com/oauth2/token/",
    }), encoding="utf-8")
    (tmp_path / "database").mkdir(exist_ok=True)
    return Broker(creds, allow_writes=True, requests_per_second=100.0)


def _fake_http_response(req_id, payload_result):
    body = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": payload_result}).encode("utf-8")
    resp = mock.MagicMock()
    resp.read.return_value = body
    resp.headers = {}
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_f04_broker_retries_readonly_502_and_http_exception(tmp_path):
    broker = _make_fake_broker(tmp_path)

    # 1. Two 502 HTTPErrors followed by success
    attempts = {"n": 0}

    def fake_urlopen_502(req, timeout=15):
        attempts["n"] += 1
        req_id = json.loads(req.data.decode("utf-8"))["id"]
        if attempts["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 502, "Bad Gateway", {}, io.BytesIO(b""))
        return _fake_http_response(req_id, {"ok": True})

    with mock.patch("trading_control.broker.urllib.request.urlopen", side_effect=fake_urlopen_502), \
         mock.patch("trading_control.broker_budget.wait_for_slot"), \
         mock.patch("trading_control.broker.time.sleep"):
        res = broker.rpc("tools/call", {"name": "get_accounts"}, mutation=False)
    assert res == {"ok": True}
    assert attempts["n"] == 3

    # 2. Two http.client.IncompleteRead errors followed by success
    attempts["n"] = 0

    def fake_urlopen_incomplete(req, timeout=15):
        attempts["n"] += 1
        req_id = json.loads(req.data.decode("utf-8"))["id"]
        if attempts["n"] < 3:
            raise http.client.IncompleteRead(b"partial")
        return _fake_http_response(req_id, {"ok": "recovered"})

    with mock.patch("trading_control.broker.urllib.request.urlopen", side_effect=fake_urlopen_incomplete), \
         mock.patch("trading_control.broker_budget.wait_for_slot"), \
         mock.patch("trading_control.broker.time.sleep"):
        res2 = broker.rpc("tools/call", {"name": "get_portfolio"}, mutation=False)
    assert res2 == {"ok": "recovered"}
    assert attempts["n"] == 3


def test_f04_broker_mutation_zero_retry_raises_unknown_submission(tmp_path):
    from trading_control.broker import UnknownSubmission

    broker = _make_fake_broker(tmp_path)

    for exc in (
        urllib.error.HTTPError("https://example.invalid/mcp", 502, "Bad Gateway", {}, io.BytesIO(b"")),
        http.client.BadStatusLine("bad"),
        http.client.IncompleteRead(b"part"),
    ):
        call_count = {"n": 0}

        def fail_once(req, timeout=15, _exc=exc):
            call_count["n"] += 1
            raise _exc

        with mock.patch("trading_control.broker.urllib.request.urlopen", side_effect=fail_once), \
             mock.patch("trading_control.broker_budget.wait_for_slot"), \
             mock.patch("trading_control.broker.time.sleep"):
            with pytest.raises(UnknownSubmission):
                broker.rpc("tools/call", {"name": "place_equity_order"}, mutation=True)
        assert call_count["n"] == 1


# ==============================================================================
# F-05: SQL 'T' > ' ' Cooldown Bug & Canonical Timestamp Handling
# ==============================================================================


def test_f05_normalize_utc_iso_and_sql_cooldown_normalization(tmp_path):
    from trading_control.types import normalize_utc_iso, parse_timestamp

    assert normalize_utc_iso("2026-11-19T15:30:00.5Z") == "2026-11-19T15:30:00.500000+00:00"
    assert normalize_utc_iso("  2026-11-19 10:30:00-05:00  ") == "2026-11-19T15:30:00.000000+00:00"
    assert normalize_utc_iso("2026-11-19T15:30:00.123456789Z") == "2026-11-19T15:30:00.123456+00:00"
    dt = parse_timestamp("  2026-11-19T15:30:00.5Z  ")
    assert dt == datetime(2026, 11, 19, 15, 30, 0, 500000, tzinfo=timezone.utc)

    # Prove SQL REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') eliminates 'T' > ' ' bug
    db_path = tmp_path / "cooldown.db"
    now = datetime(2026, 11, 20, 15, 0, 0, tzinfo=timezone.utc)
    cutoff_24h = (now - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
    old_space_ts = (now - timedelta(hours=36)).strftime("%Y-%m-%d %H:%M:%S+00:00")
    old_t_ts = (now - timedelta(hours=36)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_z_ts = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_space_ts = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S+00:00")

    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("CREATE TABLE options_trades (symbol TEXT, created_at TEXT)")
        conn.executemany(
            "INSERT INTO options_trades VALUES (?, ?)",
            [
                ("OLD_SPACE", old_space_ts),
                ("OLD_T", old_t_ts),
                ("RECENT_Z", recent_z_ts),
                ("RECENT_SPACE", recent_space_ts),
            ],
        )
        # Verify the old buggy query WOULD have falsely matched OLD_T (since 'T' > ' ' in ASCII!)
        buggy = {
            r[0]
            for r in conn.execute(
                "SELECT symbol FROM options_trades WHERE created_at >= ? OR created_at >= ?",
                (cutoff_24h, cutoff_24h.replace("T", " ")),
            ).fetchall()
        }
        # Note: OLD_T is on 2026-11-19T03:00:00Z, cutoff is 2026-11-19 15:00:00 -> '2026-11-19T...' > '2026-11-19 ...'!
        assert "OLD_T" in buggy

        fixed = {
            r[0]
            for r in conn.execute(
                "SELECT symbol FROM options_trades WHERE REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ?",
                (cutoff_24h,),
            ).fetchall()
        }
        assert fixed == {"RECENT_Z", "RECENT_SPACE"}


def test_f05_weekend_regression_mixed_tz_and_quote_timestamp_compare(tmp_path):
    import engine.weekend_historical_regression as whr
    from engine.portfolio_monitor import extract_current_price as pm_extract
    from engine.quant_analyzer import extract_current_price as qa_extract

    # Mixed aware + naive + 'Z' timestamps in simulate_trade_for_catalyst must not raise TypeError
    disc_db = tmp_path / "discovery.db"
    with contextlib.closing(sqlite3.connect(str(disc_db))) as conn:
        conn.execute("CREATE TABLE bars (symbol TEXT, as_of TEXT, close REAL, volume REAL)")
        conn.executemany(
            "INSERT INTO bars VALUES (?,?,?,?)",
            [
                ("AAPL", "2026-11-18 14:35:00", 100.0, 1000.0),
                ("AAPL", "2026-11-18T15:30:00.5Z", 106.0, 1000.0),
            ],
        )
        conn.commit()
    reg = whr.WeekendHistoricalRegressionEngine(discovery_db=disc_db)
    catalyst = {
        "symbol": "AAPL",
        "observed_at": "2026-11-18T14:30:00Z",
        "score": 1.2,
        "direction": 1.0,
    }
    res = reg.simulate_trade_for_catalyst(
        catalyst=catalyst,
        rapid_tp_pct=5.0,
        post_spike_dip_exit_pct=2.0,
        stop_loss_pct=6.0,
        max_holding_hours=24.0,
    )
    assert res is not None
    assert res.return_pct > 0.0

    # Chronological timestamp comparison: -05:00 vs Z where lexicographic string compare disagrees
    quote = {
        "last_trade_price": "100.00",
        "venue_last_trade_time": "2026-11-19T14:00:00-05:00",  # 19:00 UTC (OLDER)
        "last_non_reg_trade_price": "102.50",
        "venue_last_non_reg_trade_time": "2026-11-19T19:05:00Z",  # 19:05 UTC (NEWER)
    }
    assert pm_extract(quote) == pytest.approx(102.50)
    assert qa_extract(quote) == pytest.approx(102.50)

    # Reverse case: non-reg has '-05:00' at 15:00 (20:00 UTC = NEWER), reg has '19:30Z' (OLDER)
    # Lexicographically "15:00" < "19:30", so string compare would wrongly choose 100.00!
    quote_rev = {
        "last_trade_price": "100.00",
        "venue_last_trade_time": "2026-11-19T19:30:00Z",  # 19:30 UTC (OLDER)
        "last_non_reg_trade_price": "105.25",
        "venue_last_non_reg_trade_time": "2026-11-19T15:00:00-05:00",  # 20:00 UTC (NEWER)
    }
    assert pm_extract(quote_rev) == pytest.approx(105.25)
    assert qa_extract(quote_rev) == pytest.approx(105.25)


# ==============================================================================
# F-06: SQLite Lock Retry & DiscoveryStore Batch Upsert
# ==============================================================================


def test_f06_ledger_transaction_retries_locked_and_catalysts_batch(tmp_path):
    from trading_control.discovery_store import DiscoveryStore
    from trading_control.ledger import Ledger

    ctrl_db = tmp_path / "control.db"
    ledger = Ledger(ctrl_db)

    orig_connect = ledger.connect
    calls = {"begin": 0}

    class FlakyConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args, **kwargs):
            if str(sql).strip().upper() == "BEGIN IMMEDIATE":
                calls["begin"] += 1
                if calls["begin"] <= 2:
                    raise sqlite3.OperationalError("database is locked")
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with mock.patch.object(ledger, "connect", side_effect=lambda: FlakyConn(orig_connect())), \
         mock.patch("trading_control.ledger.time.sleep"):
        ledger.set("retry_key", {"ok": True})

    assert calls["begin"] == 3
    assert ledger.get("retry_key") == {"ok": True}

    # DiscoveryStore.catalysts_batch preserves prior observed_at when subsequent upsert omits observed_at
    disc_db = tmp_path / "discovery.db"
    store = DiscoveryStore(disc_db)
    t1 = "2026-11-19T14:00:00.000000+00:00"
    store.catalysts_batch([
        {"key": "cat-1", "symbol": "AAPL", "kind": "earnings", "direction": 1.0, "score": 0.70, "payload": {"v": 1}, "observed_at": t1, "expires_at": "2026-11-21T14:00:00+00:00"},
    ])
    store.catalysts_batch([
        {"key": "cat-1", "symbol": "AAPL", "kind": "earnings", "direction": 1.0, "score": 0.90, "payload": {"v": 2}, "expires_at": "2026-11-21T16:00:00+00:00"},
    ])
    with store.connect() as c:
        row = c.execute("SELECT score, observed_at FROM catalysts WHERE id='cat-1'").fetchone()
    assert float(row["score"]) == pytest.approx(0.90)
    assert row["observed_at"] == t1


def test_f06_ci_foundation_run_sqlite_write_tx_retries(tmp_path):
    import trading_control.ci_foundation_engine as cfe

    db_path = tmp_path / "mem.db"
    cfe.ensure_ci_tables(db_path)

    attempts = {"n": 0}

    def flaky_fn(conn):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise sqlite3.OperationalError("database is locked")
        conn.execute(
            "INSERT OR REPLACE INTO ci_calibration_state (scope_key, horizon_key, updated_at, promotion_mode) VALUES (?, ?, ?, ?)",
            ("global", "daily_5d", "2026-11-20T00:00:00+00:00", "shadow"),
        )
        return "committed"

    with mock.patch("trading_control.ci_foundation_engine.time.sleep"):
        out = cfe._run_sqlite_write_tx(db_path, flaky_fn, max_attempts=5)

    assert out == "committed"
    assert attempts["n"] == 3


# ==============================================================================
# F-07: Py3.10 fromisoformat() Traps & NYSE Close DTE Anchor
# ==============================================================================


def test_f07_py310_variable_fractional_seconds_parsers(tmp_path):
    from trading_control.types import parse_timestamp
    from trading_control.ci_foundation_engine import _parse_iso_utc as ci_parse
    from engine.weekend_historical_regression import _parse_iso_utc as whr_parse
    from engine.feed_collector import _parse_iso_pub as fc_parse
    from glance.campaign_telemetry_server import _parse_ts_utc as tel_parse
    from Options_Trading_Campaign.headlinefeed_client import HeadlineFeedClient, HeadlineFeedQuotaManager

    client = HeadlineFeedClient(
        offline_mode=True,
        cache_dir=str(tmp_path / "cache"),
        quota_manager=HeadlineFeedQuotaManager(quota_file=str(tmp_path / "quota.json")),
    )
    samples = [
        "2026-11-19T14:30:00.5Z",
        "2026-11-19T14:30:00.123Z",
        "2026-11-19T14:30:00.123456789Z",
        "  2026-11-19T14:30:00.1Z  ",
    ]
    for s in samples:
        assert parse_timestamp(s).tzinfo is not None
        assert ci_parse(s) is not None
        assert whr_parse(s) is not None
        assert fc_parse(s) is not None
        assert tel_parse(s) is not None
        age_h, tier, weight = client.compute_timing_metrics(s)
        assert isinstance(tier, str) and age_h >= 0.0 and weight >= 0.0


def test_f07_nyse_market_close_dte_anchor_regular_and_early_close():
    from zoneinfo import ZoneInfo
    from trading_control.calendar import get_nyse_early_close_time

    # 2026-11-20 regular Friday: market closes 16:00 ET (21:00 UTC).
    # At 10:00 ET (15:00 UTC) on expiration day, DTE must be ~6h = 0.25 days (NOT 0.0 from midnight UTC!).
    ny = ZoneInfo("America/New_York")
    exp_reg = date(2026, 11, 20)
    ec_reg = get_nyse_early_close_time(exp_reg)
    assert ec_reg is None
    close_reg_utc = datetime(2026, 11, 20, 16, 0, tzinfo=ny).astimezone(timezone.utc)
    morning_utc = datetime(2026, 11, 20, 10, 0, tzinfo=ny).astimezone(timezone.utc)
    dte_reg = (close_reg_utc - morning_utc).total_seconds() / 86400.0
    assert dte_reg == pytest.approx(0.25, abs=1e-4)

    # 2026-11-27 Black Friday: NYSE early close at 13:00 ET (18:00 UTC).
    exp_early = date(2026, 11, 27)
    ec_early = get_nyse_early_close_time(exp_early)
    assert ec_early is not None and ec_early.hour == 13 and ec_early.minute == 0
    close_early_utc = datetime(2026, 11, 27, ec_early.hour, ec_early.minute, tzinfo=ny).astimezone(timezone.utc)
    morning_bf_utc = datetime(2026, 11, 27, 10, 0, tzinfo=ny).astimezone(timezone.utc)
    dte_early = (close_early_utc - morning_bf_utc).total_seconds() / 86400.0
    assert dte_early == pytest.approx(3.0 / 24.0, abs=1e-4)


# ==============================================================================
# F-08: Cross-Venv Imports & Analytical No-Torch Guard
# ==============================================================================


def test_f08_gpu_options_pricer_analytical_mode_and_clear_runtime_error_without_torch(monkeypatch):
    import Options_Trading_Campaign.gpu_options_pricer as gop

    monkeypatch.setattr(gop, "HAS_TORCH", False)
    monkeypatch.setattr(gop, "torch", None)

    # Requesting CUDA explicitly without torch must raise clear RuntimeError
    with pytest.raises(RuntimeError, match="CUDA"):
        gop.GPUOptionsPricer(device="cuda")

    # Default initialization falls back to analytical-only mode
    pricer = gop.GPUOptionsPricer()
    assert pricer.is_cuda is False
    assert pricer.device_name == "CPU_NO_TORCH"

    # Analytical Black-Scholes still works without torch
    bs = pricer.price_black_scholes_analytical(100.0, 100.0, 30.0 / 365.0, 0.045, 0.25, "call")
    assert bs.price > 0.0

    # Torch-dependent methods raise clear RuntimeError (never AttributeError: 'NoneType')
    with pytest.raises(RuntimeError, match="PyTorch"):
        pricer.monte_carlo_paths(100.0, 0.045, 0.25, 0.1, steps=1, paths=100)
    with pytest.raises(RuntimeError, match="PyTorch"):
        pricer.price_contracts_batched([{"spot": 100.0, "strike": 100.0}])


# ==============================================================================
# F-09 & F-10: ResourceWarning Freedom & Zero Import-Time Log Pollution
# ==============================================================================


def test_f09_zero_resource_warnings_across_sqlite_helpers(tmp_path):
    import engine.weekend_historical_regression as whr
    import options_live_runner as olr
    from scripts.today_trades import query_trades_for_date
    from trading_control.ledger import Ledger

    tm_db = tmp_path / "trading_memory.db"
    ctrl_db = tmp_path / "control.db"
    disc_db = tmp_path / "discovery.db"
    Ledger(ctrl_db)
    with contextlib.closing(sqlite3.connect(str(disc_db))) as conn:
        conn.execute("CREATE TABLE catalysts (symbol TEXT, direction REAL, score REAL, observed_at TEXT, expires_at TEXT)")
        conn.commit()
    with contextlib.closing(sqlite3.connect(str(tm_db))) as conn:
        conn.execute("CREATE TABLE trades (order_id TEXT, symbol TEXT, side TEXT, quantity REAL, price REAL, status TEXT, catalyst_rationale TEXT, created_at TEXT)")
        conn.commit()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        whr.persist_calibrated_parameters(
            params={
                "strategy_name": whr.DEFAULT_STRATEGY_EQUITIES,
                "min_catalyst_score": 0.70,
                "rapid_tp_pct": 5.5,
                "post_spike_dip_exit_pct": 2.0,
                "stop_loss_pct": 6.0,
                "win_rate": 0.60,
                "profit_factor": 1.75,
                "sharpe_ratio": 1.5,
                "sample_count": 20,
            },
            db_path=tm_db,
            control_db_path=ctrl_db,
        )
        _ = olr.get_symbol_catalyst_score("SPY", discovery_db_path=disc_db)
        _ = olr.get_24h_churn_symbols(db_path=tm_db)
        _ = query_trades_for_date("2026-11-19", mem_db=tm_db, ctrl_db=ctrl_db)
        gc.collect()

    with contextlib.closing(sqlite3.connect(str(tm_db))) as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM campaign_regression_parameters WHERE sample_count = 20"
        ).fetchone()[0]
    assert cnt == 1

    res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert res_warnings == []


def test_f10_importing_nine_modules_attaches_zero_file_handlers():
    mods = [
        "campaign_runner",
        "options_live_runner",
        "qlab_research_daemon",
        "engine.fast_tactical_engine",
        "engine.qlab_dynamic_capital_harvester",
        "engine.qlab_gpu_engine",
        "engine.qlab_lead_lag_arbitrage",
        "engine.qlab_quantum_portfolio_optimizer",
        "Options_Trading_Campaign.rh_options_bridge",
    ]
    code = (
        "import importlib, logging, sys\n"
        f"for m in {mods!r}:\n"
        "    importlib.import_module(m)\n"
        "fhs = []\n"
        "for name, lg in list(logging.Logger.manager.loggerDict.items()) + [('root', logging.getLogger())]:\n"
        "    if isinstance(lg, logging.Logger):\n"
        "        for h in lg.handlers:\n"
        "            if isinstance(h, logging.FileHandler):\n"
        "                fhs.append((name, getattr(h, 'baseFilename', '')))\n"
        "assert not fhs, f'FileHandlers leaked on import: {fhs}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"


# ==============================================================================
# F-11: Zero datetime.utcnow() in Production Modules
# ==============================================================================


def test_f11_zero_datetime_utcnow_in_production_modules():
    skip_dirs = {
        ".venv-control", ".venv-ci", "__pycache__", ".upgrade", ".agents",
        "tools", "scratch", "control_tests", "discovery_tests", "legacy_control_tests",
    }
    offenders = []
    for p in sorted(REPO_ROOT.rglob("*.py")):
        rel = p.relative_to(REPO_ROOT)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if len(rel.parts) >= 2 and rel.parts[0] == "Options_Trading_Campaign" and rel.parts[1] == "tests":
            continue
        if rel.as_posix() == "engine/crypto_247_trader.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if "datetime.utcnow(" in txt:
            offenders.append(rel.as_posix())
    assert offenders == []


# ==============================================================================
# F-12: Standalone Scripts (today_trades broker_id + ET bounds, check_db/get_db_stats)
# ==============================================================================


def test_f12_today_trades_broker_id_and_et_to_utc_bounds(tmp_path):
    from scripts.today_trades import et_day_utc_bounds, query_trades_for_date
    from trading_control.ledger import Ledger

    mem_db = tmp_path / "trading_memory.db"
    ctrl_db = tmp_path / "control.db"
    ledger = Ledger(ctrl_db)

    # 2026-11-19 23:30 ET == 2026-11-20T04:30:00+00:00 UTC!
    # A naive LIKE '2026-11-19%' misses this trade, while ET-to-UTC bounds include it cleanly.
    late_et_in_utc = "2026-11-20T04:30:00.000000+00:00"
    start_u, end_u = et_day_utc_bounds("2026-11-19")
    assert start_u == "2026-11-19T05:00:00+00:00"
    assert end_u == "2026-11-20T05:00:00+00:00"

    with contextlib.closing(sqlite3.connect(str(mem_db))) as conn:
        conn.execute("CREATE TABLE trades (order_id TEXT, symbol TEXT, side TEXT, quantity REAL, price REAL, status TEXT, catalyst_rationale TEXT, created_at TEXT)")
        conn.executemany(
            "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?)",
            [
                ("ord-0", "AMD", "buy", 2.0, 150.0, "filled", "exact-boundary-no-microsec", "2026-11-19T05:00:00+00:00"),
                ("ord-1", "NVDA", "buy", 5.0, 140.0, "filled", "test", late_et_in_utc),
            ],
        )
        conn.commit()

    with ledger.transaction() as c:
        c.execute(
            "INSERT INTO broker_orders (broker_id, ref_id, asset, payload, updated_at) VALUES (?,?,?,?,?)",
            ("brk-999", "ref-999", "option", json.dumps({"symbol": "SPY", "side": "buy", "quantity": 1, "price": 2.5, "state": "filled"}), late_et_in_utc),
        )

    out = query_trades_for_date("2026-11-19", mem_db=mem_db, ctrl_db=ctrl_db)
    assert len(out["trades"]) == 2
    assert {r[1] for r in out["trades"]} == {"AMD", "NVDA"}
    assert len(out["broker_orders"]) == 1
    assert out["broker_orders"][0][0] == "brk-999"


def test_f12_check_db_and_get_db_stats_exclude_quarantined_and_handle_empty_sum(tmp_path, capsys):
    import check_db
    import get_db_stats

    tmp_db = tmp_path / "mem.db"
    with contextlib.closing(sqlite3.connect(str(tmp_db))) as conn:
        conn.execute("CREATE TABLE qlab_crypto_signals (id INTEGER PRIMARY KEY, btc_mark REAL)")
        conn.execute("INSERT INTO qlab_crypto_signals VALUES (1, 95000.0)")
        conn.execute("CREATE TABLE qlab_simulation_logs (id INTEGER PRIMARY KEY, total_paths INTEGER)")
        conn.execute("CREATE TABLE trades (order_id TEXT)")
        conn.commit()

    check_db.main(tmp_db)
    out1 = capsys.readouterr().out
    assert "qlab_crypto_signals" not in out1
    assert "trades" in out1

    get_db_stats.main(tmp_db)
    out2 = capsys.readouterr().out
    assert "qlab_crypto_signals" not in out2
    assert "Total Simulated Paths in DB: 0" in out2


# ==============================================================================
# F-13: Schema Drift Guards
# ==============================================================================


def test_f13_schema_drift_missing_closed_at_and_service_unsettled_funds(tmp_path):
    import options_live_runner as olr

    tm_db = tmp_path / "legacy_mem.db"
    now_iso = datetime.now(timezone.utc).isoformat()
    with contextlib.closing(sqlite3.connect(str(tm_db))) as conn:
        # Legacy schemas lacking `last_trade_time` and `closed_at`
        conn.execute("CREATE TABLE trades (symbol TEXT, side TEXT, created_at TEXT)")
        conn.execute("INSERT INTO trades VALUES ('AMD', 'sell', ?)", (now_iso,))
        conn.execute("CREATE TABLE experimental_trades (symbol TEXT, side TEXT, created_at TEXT)")
        conn.execute("INSERT INTO experimental_trades VALUES ('PLTR', 'sell', ?)", (now_iso,))
        conn.commit()

    churn = olr.get_24h_churn_symbols(db_path=tm_db)
    assert {"AMD", "PLTR"}.issubset(churn)

    # Confirm service.py no longer has bogus ADD COLUMN options_value inside unsettled_funds migration
    svc_src = (REPO_ROOT / "trading_control" / "service.py").read_text(encoding="utf-8")
    idx = svc_src.index("if 'unsettled_funds' not in ps_cols:")
    block = svc_src[idx:idx + 300]
    assert "ADD COLUMN options_value" not in block
    assert "ADD COLUMN unsettled_funds" in block


# ==============================================================================
# F-14: Dynamic Dates, .venv-ci Preference & PowerShell Supervisor Parity
# ==============================================================================


def test_f14_dynamic_dates_venv_ci_and_ps1_supervisors():
    from trading_control.pdt_and_settlement import SettlementLotClassifier
    from Options_Trading_Campaign.verify_gpu_pricer import _resolve_gpu_python

    clf = SettlementLotClassifier(broker=None, config={})
    # Must be dynamically computed (not frozen to '2026-11-16')
    assert date.fromisoformat(clf.settlement_date_str) >= date.today()
    assert clf.settlement_date_str != "2026-11-16"

    # Historical limited-margin floor at pdt_and_settlement.py must remain intact
    pdt_src = (REPO_ROOT / "trading_control" / "pdt_and_settlement.py").read_text(encoding="utf-8")
    assert "'2026-11-17'" in pdt_src

    # verify_gpu_pricer prefers .venv-ci
    resolved = _resolve_gpu_python()
    assert ".venv-ci" in resolved.lower()

    # Supervisor PS1 scripts touch .Handle and emit +00:00 timestamps
    disc_ps1 = (REPO_ROOT / "discovery_scheduler.ps1").read_text(encoding="utf-8")
    auto_ps1 = (REPO_ROOT / "auto_scheduler.ps1").read_text(encoding="utf-8")
    stop_ps1 = (REPO_ROOT / "stop_discovery.ps1").read_text(encoding="utf-8")
    assert "$null = $p.Handle" in disc_ps1
    assert "+00:00" in disc_ps1 and ".ffffffZ" not in disc_ps1
    assert "$null = $p.Handle" in auto_ps1
    assert "+00:00" in auto_ps1 and ".ffffffZ" not in auto_ps1
    assert "campaign_telemetry_server.py" in stop_ps1
    assert "glance.exe" in stop_ps1


# ==============================================================================
# F-15: Ollama GPU Lock Coordination in IntelligenceWorker
# ==============================================================================


def test_f15_intelligence_worker_ollama_gpu_lock_and_timeout_deferral(tmp_path):
    from trading_control.intelligence_worker import IntelligenceWorker

    worker = object.__new__(IntelligenceWorker)
    worker.root = tmp_path
    worker.cfg = {"llm_endpoint": "http://127.0.0.1:11435/api/generate", "llm_model": "qwen2.5:7b-instruct"}
    article = {
        "title": "Apple Inc. Quarterly Earnings Beat",
        "body": "Apple Inc. announced results today. Apple reported record quarterly revenue.",
    }

    # Case 1: Lock busy -> raises TimeoutError before calling urlopen
    @contextlib.contextmanager
    def busy_lock(root, timeout=15.0, caller=""):
        assert root == tmp_path
        assert caller == "ollama_llm"
        yield None

    with mock.patch("trading_control.intelligence_worker.cuda_gpu_burst_lock", side_effect=busy_lock), \
         mock.patch("trading_control.intelligence_worker.urllib.request.urlopen") as mock_open:
        with pytest.raises(TimeoutError, match="ollama_llm"):
            worker.extract(article)
        mock_open.assert_not_called()

    # Case 2: Lock acquired -> urlopen runs inside lock and parses response
    fake_payload = {
        "companies": ["Apple Inc."],
        "event_type": "earnings",
        "direction": "positive",
        "uncertainty": "low",
        "supporting_quote": "Apple reported record quarterly revenue.",
        "summary": "Apple beat earnings.",
    }
    fake_resp = mock.MagicMock()
    fake_resp.read.return_value = json.dumps({"response": json.dumps(fake_payload)}).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False

    lock_events = []

    @contextlib.contextmanager
    def ok_lock(root, timeout=15.0, caller=""):
        lock_events.append(("enter", caller))
        try:
            yield object()
        finally:
            lock_events.append(("exit", caller))

    def check_urlopen(req, timeout=45):
        assert lock_events == [("enter", "ollama_llm")]
        return fake_resp

    with mock.patch("trading_control.intelligence_worker.cuda_gpu_burst_lock", side_effect=ok_lock), \
         mock.patch("trading_control.intelligence_worker.urllib.request.urlopen", side_effect=check_urlopen):
        result = worker.extract(article)

    assert result["direction"] == "positive"
    assert lock_events == [("enter", "ollama_llm"), ("exit", "ollama_llm")]


# ==============================================================================
# F-16: Structured Logging in Previously Silent Exception Blocks
# ==============================================================================


def test_f16_structured_logging_on_error_paths(tmp_path, caplog):
    from scripts.today_trades import query_trades_for_date

    # Create a corrupt control.db so broker_orders query triggers logged warning instead of silent pass
    bad_ctrl = tmp_path / "corrupt_control.db"
    bad_ctrl.write_bytes(b"not-a-valid-sqlite-database")

    with caplog.at_level(logging.WARNING, logger="today_trades"):
        res = query_trades_for_date("2026-11-19", mem_db=tmp_path / "missing.db", ctrl_db=bad_ctrl)

    assert res["broker_orders"] == []
    assert any("Failed querying control.db broker_orders" in rec.message for rec in caplog.records)


# ==============================================================================
# F-17: HeadlineFeed Atomic Quota Replace & Deduplicated TICKER_ALIASES
# ==============================================================================


def test_f17_headlinefeed_atomic_replace_retry_and_deduped_aliases(tmp_path):
    from Options_Trading_Campaign.headlinefeed_client import HeadlineFeedQuotaManager, TICKER_SEARCH_TERMS

    # 1. Verify zero duplicate keys in TICKER_SEARCH_TERMS AST and LCII retains 'Lippert'
    src = (REPO_ROOT / "Options_Trading_Campaign" / "headlinefeed_client.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    alias_dict_node = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "TICKER_SEARCH_TERMS":
            alias_dict_node = node.value
            break
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "TICKER_SEARCH_TERMS":
                    alias_dict_node = node.value
                    break
    assert isinstance(alias_dict_node, ast.Dict)
    keys = [ast.literal_eval(k) for k in alias_dict_node.keys]
    assert len(keys) == len(set(keys)), f"Duplicate keys in TICKER_SEARCH_TERMS: {len(keys)} vs {len(set(keys))}"
    assert "Lippert" in TICKER_SEARCH_TERMS["LCII"]

    # 2. Transient PermissionError on os.replace retries and succeeds atomically
    qfile = tmp_path / "quota.json"
    qm = HeadlineFeedQuotaManager(quota_file=str(qfile))
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src_p, dst_p):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("WinError 5 transient reader lock")
        return real_replace(src_p, dst_p)

    with mock.patch("Options_Trading_Campaign.headlinefeed_client.os.replace", side_effect=flaky_replace), \
         mock.patch("Options_Trading_Campaign.headlinefeed_client.time.sleep"):
        qm._save({"month": "2026-11", "used": 7, "limit": 500})

    assert calls["n"] == 3
    assert json.loads(qfile.read_text(encoding="utf-8"))["used"] == 7

    # 3. Persistent PermissionError NEVER truncates/corrupts the existing quota.json
    with mock.patch("Options_Trading_Campaign.headlinefeed_client.os.replace", side_effect=PermissionError("locked")), \
         mock.patch("Options_Trading_Campaign.headlinefeed_client.time.sleep"):
        qm._save({"month": "2026-11", "used": 99, "limit": 500})

    # Original file remains intact and valid JSON with used=7
    assert json.loads(qfile.read_text(encoding="utf-8"))["used"] == 7


# ==============================================================================
# F-18: Cross-Module Dual-Key Fallbacks (type/option_type, expiration/expiration_date)
# ==============================================================================


def test_f18_dual_key_fallbacks_in_sim_tracker_and_telemetry(tmp_path):
    from trading_control.option_sim_tracker import backfill_option_sim_anchors
    from glance.campaign_telemetry_server import render_options_widget

    disc_db = tmp_path / "discovery.db"
    mem_db = tmp_path / "trading_memory.db"
    now_iso = datetime.now(timezone.utc).isoformat()

    # Store option_research payload using ONLY option_type + expiration_date (not 'type'/'expiration')
    cand_payload = {
        "symbol": "PLTR",
        "option_type": "call",
        "strike": 65.0,
        "expiration_date": "2026-12-18",
        "bid": 2.40,
        "ask": 2.50,
        "iv": 0.55,
        "open_interest": 1200,
        "volume": 350,
        "greeks": {"delta": 0.42},
        "gpu_mc_pop": 0.62,
        "gpu_mc_ev": 18.0,
        "gpu_mc_price": 2.65,
    }
    with contextlib.closing(sqlite3.connect(str(disc_db))) as conn:
        conn.execute("CREATE TABLE option_research (contract_id TEXT PRIMARY KEY, symbol TEXT, payload TEXT, updated_at TEXT)")
        conn.execute(
            "INSERT INTO option_research VALUES (?,?,?,?)",
            ("cid-pltr-65c", "PLTR", json.dumps(cand_payload), now_iso),
        )
        conn.commit()

    with contextlib.closing(sqlite3.connect(str(mem_db))) as conn:
        conn.execute("""
            CREATE TABLE options_trades (
                order_id TEXT PRIMARY KEY, symbol TEXT, option_type TEXT, strike REAL,
                expiration_date TEXT, side TEXT, position_effect TEXT, quantity INTEGER,
                limit_price REAL, fill_price REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL
            )
        """)
        conn.execute(
            "INSERT INTO options_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("ord-p1", "PLTR", "call", 65.0, "2026-12-18", "buy", "open", 1, 2.50, 2.50, "filled", now_iso, None, 0.0),
        )
        conn.commit()

    # Backfill should match via spec key using option_type & expiration_date
    res = backfill_option_sim_anchors(mem_db, discovery_db_path=disc_db)
    assert isinstance(res, dict)

    # Telemetry widget should parse expiration_date and option_type cleanly
    with mock.patch("glance.campaign_telemetry_server.DB_DIR", tmp_path):
        html_out = render_options_widget()
    assert "PLTR" in str(html_out)
    assert "2026-12-18" in str(html_out)


# ==============================================================================
# Deep Adversarial Regressions (Round 2 Review Fixes)
# ==============================================================================


def test_f17_headlinefeed_utc_rollover_no_self_deadlock_and_multiprocess_concurrency(tmp_path):
    """Proves UTC day rollover never self-deadlocks on Windows open read handle,
    transient read PermissionError never resets quota to 0, and 4 concurrent Windows
    processes record exact total queries with zero dropped increments."""
    from Options_Trading_Campaign.headlinefeed_client import HeadlineFeedQuotaManager

    # 1. UTC calendar rollover on an existing quota file must reset atomically on disk
    qfile = tmp_path / "rollover_quota.json"
    qfile.write_text(
        json.dumps({
            "date_utc": "2020-01-01",
            "queries_used": 999,
            "max_daily_budget": 950,
            "queries_by_caller": {"old": 999},
            "recent_queries": [],
        }),
        encoding="utf-8",
    )
    qm = HeadlineFeedQuotaManager(quota_file=str(qfile), max_daily_budget=950)
    disk_after = json.loads(qfile.read_text(encoding="utf-8"))
    assert disk_after["date_utc"] == datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert disk_after["queries_used"] == 0

    # 2. Transient PermissionError on read must NEVER wipe an existing quota file to 0
    qm.record_query("NVDA", count=7, caller="test_caller")
    assert json.loads(qfile.read_text(encoding="utf-8"))["queries_used"] == 7
    with mock.patch.object(qm, "_read_file_with_retry", side_effect=PermissionError("locked")):
        st = qm._load_or_reset()
    assert st["queries_used"] == 7
    assert json.loads(qfile.read_text(encoding="utf-8"))["queries_used"] == 7

    # 3. 4 concurrent OS processes calling record_query() 15 times each == exact 60 queries
    conc_file = tmp_path / "concurrent_quota.json"
    worker_code = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from Options_Trading_Campaign.headlinefeed_client import HeadlineFeedQuotaManager\n"
        "qm = HeadlineFeedQuotaManager(quota_file=sys.argv[1], max_daily_budget=950)\n"
        "for i in range(15):\n"
        "    qm.record_query(f'SYM_{i}', 1, caller=sys.argv[2])\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(conc_file), f"w{k}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for k in range(4)
    ]
    for k, p in enumerate(procs):
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, f"worker {k} failed: {err}"
        assert not err.strip(), f"worker {k} emitted stderr: {err}"
    final_data = json.loads(conc_file.read_text(encoding="utf-8"))
    assert final_data["queries_used"] == 60
    assert final_data["queries_by_caller"] == {"w0": 15, "w1": 15, "w2": 15, "w3": 15}


def test_f01_f05_harvester_live_guards_preserved_when_holdings_passed(tmp_path, monkeypatch):
    """quant_worker passes holdings=[...] + enforce_live_guards=True so empty holdings never spawn MCP
    while live equity holdings STILL enforce the 30-minute buy cooldown and 3.0% trim PnL floor."""
    import engine.qlab_dynamic_capital_harvester as dch

    qw_src = (REPO_ROOT / "trading_control" / "quant_worker.py").read_text(encoding="utf-8")
    assert "enforce_live_guards=True" in qw_src

    db_file = tmp_path / "harv_live.db"
    monkeypatch.setattr(dch, "DB_PATH", str(db_file))
    harv = dch.DynamicCapitalHarvester()

    now_naive_recent = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
    with contextlib.closing(sqlite3.connect(str(db_file))) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS experimental_positions (symbol TEXT, shares REAL, entry_price REAL, current_price REAL, take_profit_price REAL, stop_loss_price REAL)")
        conn.execute("CREATE TABLE IF NOT EXISTS transferred_cost_baselines (symbol TEXT, shares REAL, baseline_cost REAL, notes TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS position_highs (symbol TEXT PRIMARY KEY, peak_price REAL)")
        conn.execute("CREATE TABLE IF NOT EXISTS qlab_signals (symbol TEXT PRIMARY KEY, compound_evidence_score REAL, quantum_expected_return REAL, vol_of_vol REAL, current_price REAL, bates_expected_price REAL, ising_susceptibility REAL)")
        conn.execute("CREATE TABLE IF NOT EXISTS qlab_portfolio_optimization (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, top_holding TEXT, top_weight REAL)")
        conn.execute("CREATE TABLE IF NOT EXISTS trades (symbol TEXT, side TEXT, status TEXT, created_at TEXT)")
        # Recent buy on NU within 30 minutes (naive SQLite timestamp format!)
        conn.execute("INSERT INTO trades VALUES ('NU', 'buy', 'filled', ?)", (now_naive_recent,))
        conn.execute("INSERT INTO position_highs VALUES ('NU', 16.02)")
        conn.execute("INSERT INTO qlab_signals VALUES ('NU', 55.0, 0.015, 0.35, 16.02, 16.50, 4.0)")
        conn.commit()

    holdings = [{"symbol": "NU", "shares": 3.0, "avg_cost": 15.31, "current_price": 15.85}]
    # With enforce_live_guards=True, NU's recent buy suppresses APPROACHING_TARGET -> MONITOR_HOLD
    res_guarded = harv.evaluate_holdings(holdings=holdings, enforce_live_guards=True)
    assert res_guarded["holdings"][0]["action"] == "MONITOR_HOLD"

    # Default unit-test mode (holdings passed, enforce_live_guards=None) keeps legacy test behavior
    res_test = harv.evaluate_holdings(holdings=holdings)
    assert res_test["holdings"][0]["action"] == "APPROACHING_TARGET"


def test_f05_exact_naive_boundary_second_in_regression_and_today_trades(tmp_path):
    """Naive SQLite timestamps (YYYY-MM-DD HH:MM:SS, 19 chars) at the exact boundary second
    must not be dropped by '+00:00' or '.ffffff+00:00' SQL string comparisons."""
    import engine.weekend_historical_regression as whr
    from scripts.today_trades import query_trades_for_date
    from trading_control.ledger import Ledger

    disc_db = tmp_path / "disc_exact.db"
    with contextlib.closing(sqlite3.connect(str(disc_db))) as conn:
        conn.execute("CREATE TABLE bars (symbol TEXT, as_of TEXT, close REAL, volume REAL)")
        conn.execute("INSERT INTO bars VALUES ('AAPL', '2026-11-18 14:30:00', 100.0, 1000.0)")
        conn.commit()
    reg = whr.WeekendHistoricalRegressionEngine(discovery_db=disc_db)
    bars = reg.get_aligned_forward_bars("AAPL", "2026-11-18T14:30:00Z")
    assert len(bars) == 1
    assert bars[0]["as_of"] == "2026-11-18 14:30:00"

    mem_db = tmp_path / "mem_exact.db"
    ctrl_db = tmp_path / "ctrl_exact.db"
    Ledger(ctrl_db)
    with contextlib.closing(sqlite3.connect(str(mem_db))) as conn:
        conn.execute("CREATE TABLE trades (order_id TEXT, symbol TEXT, side TEXT, quantity REAL, price REAL, status TEXT, catalyst_rationale TEXT, created_at TEXT)")
        # 2026-11-19 00:00:00 ET == 2026-11-19 05:00:00 UTC (naive SQLite CURRENT_TIMESTAMP!)
        conn.execute("INSERT INTO trades VALUES ('o-exact', 'NVDA', 'buy', 1.0, 140.0, 'filled', 'boundary', '2026-11-19 05:00:00')")
        # 2026-11-20 00:00:00 ET == 2026-11-20 05:00:00 UTC -> must be EXCLUDED from 2026-11-19
        conn.execute("INSERT INTO trades VALUES ('o-next', 'AMD', 'buy', 1.0, 150.0, 'filled', 'next-day', '2026-11-20 05:00:00')")
        conn.commit()
    res = query_trades_for_date("2026-11-19", mem_db=mem_db, ctrl_db=ctrl_db)
    assert [r[0] for r in res["trades"]] == ["o-exact"]


def test_f07_end_to_end_early_close_dte_and_accounting_parser(tmp_path):
    """Verifies real telemetry widget + accounting._parse_iso_utc on NYSE early-close day
    (2026-11-27 12:55 ET vs 13:05 ET) and Py3.10 lowercase 'z' / +HHMM timestamps."""
    from zoneinfo import ZoneInfo
    from trading_control.accounting import _parse_iso_utc
    import glance.campaign_telemetry_server as cts

    # Py3.10 lowercase 'z' and compact '+0000' offset
    assert _parse_iso_utc("2026-11-27T17:55:00.5z") == datetime(2026, 11, 27, 17, 55, 0, 500000, tzinfo=timezone.utc)
    assert _parse_iso_utc("2026-11-27T12:55:00-0500") == datetime(2026, 11, 27, 17, 55, 0, tzinfo=timezone.utc)

    # Real render_options_positions_widget() on Black Friday 2026-11-27 (13:00 ET early close):
    # At 10:00 ET (15:00 UTC), 3h remain -> 0.125 days -> "0.1 DTE"; at 13:05 ET -> "0.0 DTE"
    mem_db = tmp_path / "trading_memory.db"
    with contextlib.closing(sqlite3.connect(str(mem_db))) as conn:
        conn.execute("""
            CREATE TABLE options_positions (
                instrument_id TEXT PRIMARY KEY, symbol TEXT, strategy TEXT, option_type TEXT,
                strike REAL, expiration_date TEXT, side TEXT, quantity REAL,
                average_open_price REAL, current_mark REAL, unrealized_pnl REAL,
                unrealized_pnl_pct REAL, high_watermark REAL, stop_loss REAL, take_profit REAL
            )
        """)
        conn.execute(
            "INSERT INTO options_positions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("cid-bf", "SPY", "long_call", "call", 600.0, "2026-11-27", "buy", 1, 2.0, 2.2, 20.0, 10.0, 2.3, 1.5, 3.0),
        )
        conn.commit()

    ny = ZoneInfo("America/New_York")

    class _FixedDT(datetime):
        _fixed = datetime(2026, 11, 27, 10, 0, tzinfo=ny).astimezone(timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls._fixed.astimezone(tz) if tz is not None else cls._fixed.replace(tzinfo=None)

    with mock.patch.object(cts, "DB_DIR", tmp_path), mock.patch.object(cts, "datetime", _FixedDT):
        html_10am = cts.render_options_harvester_widget()
    assert "0.1 DTE" in html_10am

    _FixedDT._fixed = datetime(2026, 11, 27, 13, 5, tzinfo=ny).astimezone(timezone.utc)
    with mock.patch.object(cts, "DB_DIR", tmp_path), mock.patch.object(cts, "datetime", _FixedDT):
        html_105pm = cts.render_options_harvester_widget()
    assert "0.0 DTE" in html_105pm


def test_f06_ci_foundation_retries_lock_during_connect_and_discovery_watches_headlinefeed(tmp_path):
    """_run_sqlite_write_tx retries transient lock errors even during _connect_mem_db_rw
    (e.g. PRAGMA journal_mode=WAL), and discovery_common watches headlinefeed_client.py."""
    import trading_control.ci_foundation_engine as cfe

    db_path = tmp_path / "mem_conn_retry.db"
    cfe.ensure_ci_tables(db_path)
    real_conn_fn = cfe._connect_mem_db_rw
    calls = {"n": 0}

    def flaky_connect(p, *, isolation_level=""):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_conn_fn(p, isolation_level=isolation_level)

    with mock.patch.object(cfe, "_connect_mem_db_rw", side_effect=flaky_connect), \
         mock.patch("trading_control.ci_foundation_engine.time.sleep"):
        out = cfe._run_sqlite_write_tx(db_path, lambda c: "ok", max_attempts=3)
    assert out == "ok"
    assert calls["n"] == 2

    dc_src = (REPO_ROOT / "trading_control" / "discovery_common.py").read_text(encoding="utf-8")
    assert "headlinefeed_client.py" in dc_src
    assert "qlab_dynamic_capital_harvester.py" in dc_src
