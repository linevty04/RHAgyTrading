"""
Comprehensive verification tests for all Standalone / Direct-Launch Runner, Bridge,
Scanner, Strategy, Backtester, Fast Tactical, and Zero-Shot Model QC Review fixes.

Strictly uses pytest `tmp_path` / isolated SQLite databases and mocks/fakes —
NEVER touches production `database/*.db`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
OPTIONS_DIR = REPO_ROOT / "Options_Trading_Campaign"
ENGINE_DIR = REPO_ROOT / "engine"

for p in (str(REPO_ROOT), str(OPTIONS_DIR), str(ENGINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import options_live_runner
import campaign_runner
from Options_Trading_Campaign.rh_options_bridge import (
    BridgeConnectionError,
    BridgeTimeoutError,
    OptionContract,
    OptionOrderPayload,
    OptionQuote,
    OrderBookSnapshot,
    OrderLeg,
    RobinhoodOptionsBridge,
)
from Options_Trading_Campaign.live_radar_scanner import (
    LiveRadarScanner,
    evaluate_candidate_path_payoff,
)
from Options_Trading_Campaign.options_strategies import (
    StrategyCandidate,
    StrategyMatrix,
)
from Options_Trading_Campaign.options_backtester import (
    OptionsBacktester,
    SimulatedPosition,
    expand_strategy_mode,
    generate_nyse_trading_sessions,
    is_nyse_trading_session,
)
from engine.fast_tactical_engine import FastTacticalEngine
from engine.jav_zeroshot_model import (
    HAS_TORCH,
    JAVZeroShotEngine,
    JAVZeroShotNetwork,
    save_calibrated_checkpoint,
)
from engine.quant_analyzer import RobinhoodBridge as EquityRobinhoodBridge


# =============================================================================
# Helpers
# =============================================================================

def _make_disconnected_live_bridge(account_number: str = "YOUR_RH_ACCOUNT_ID") -> RobinhoodOptionsBridge:
    bridge = object.__new__(RobinhoodOptionsBridge)
    bridge.requested_mode = "live"
    bridge.active_mode = "live"
    bridge.is_live = True
    bridge.live_orders_enabled = True
    bridge.req_id = 0
    bridge.account_number = account_number
    bridge.paper_broker = None
    bridge.feed = None
    bridge.proc = None
    bridge._stdout_queue = None
    bridge._stdout_queue_proc = None
    bridge._stdout_reader_thread = None
    bridge._snapshot_generation = 0
    bridge.last_positions_snapshot_meta = None
    return bridge


def _seed_live_positions_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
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
                delta REAL DEFAULT 0.0
            )
            """
        )
        conn.execute(
            """
            INSERT INTO options_positions (
                instrument_id, symbol, strategy, option_type, strike, expiration_date,
                side, quantity, average_open_price, current_mark, unrealized_pnl,
                unrealized_pnl_pct, collateral_locked, high_watermark, stop_loss,
                take_profit, created_at, updated_at, delta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "live-inst-1", "SOFI", "momentum_call", "call", 10.0, "2026-12-18",
                "buy", 2, 1.00, 1.25, 50.0, 25.0, 200.0, 1.42, 1.15, 1.38,
                "2026-12-01T15:00:00+00:00", "2026-12-01T15:30:00+00:00", 0.45,
            ),
        )
        conn.execute(
            """
            INSERT INTO options_positions (
                instrument_id, symbol, strategy, option_type, strike, expiration_date,
                side, quantity, average_open_price, current_mark, unrealized_pnl,
                unrealized_pnl_pct, collateral_locked, high_watermark, stop_loss,
                take_profit, created_at, updated_at, delta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "live-inst-2", "PLTR", "wheel_csp", "put", 20.0, "2026-12-18",
                "sell", 1, 0.80, 0.65, 15.0, 18.75, 2000.0, 0.80, 1.04, 0.50,
                "2026-12-01T15:00:00+00:00", "2026-12-01T15:30:00+00:00", -0.25,
            ),
        )
        conn.commit()


# =============================================================================
# 1. Missing Holdings Snapshot Erasing Production Option State
# =============================================================================

class TestAuthoritativeHoldingsSnapshotProtection:
    def test_strict_live_mode_construction_creates_no_paper_book(self, tmp_path):
        with patch.object(
            RobinhoodOptionsBridge,
            "_probe_mcp_server",
            side_effect=BridgeConnectionError("MCP down"),
        ):
            with pytest.raises(BridgeConnectionError):
                RobinhoodOptionsBridge(mode="live", cache_dir=str(tmp_path), live_orders_enabled=True)

        # Even when live probe succeeds, paper_broker must NOT be instantiated in live mode
        with patch.object(RobinhoodOptionsBridge, "_probe_mcp_server", return_value=None):
            b = RobinhoodOptionsBridge(mode="live", cache_dir=str(tmp_path), live_orders_enabled=True)
            assert b.requested_mode == "live"
            assert b.paper_broker is None
            assert b.feed is None
            b.close()

    def test_live_positions_snapshot_interrupted_page_sequence_never_falls_back_to_paper(self):
        bridge = _make_disconnected_live_bridge()
        page1 = {
            "result": {
                "structuredContent": {
                    "data": {
                        "results": [{"option_id": "live-inst-1", "chain_symbol": "SOFI", "quantity": "2"}],
                        "next": "https://api.robinhood.com/options/positions/?cursor=page2",
                    }
                }
            }
        }
        page2_err = {"error": {"code": -32000, "message": "Broker 503 on page 2"}}
        bridge._send_raw_jsonrpc = MagicMock(side_effect=[page1, page2_err])

        snap = bridge.get_positions_snapshot("YOUR_RH_ACCOUNT_ID", nonzero=True)
        assert snap["authoritative"] is False
        assert snap["complete"] is False
        assert snap["source"] == "error"
        assert snap["account_number"] == "YOUR_RH_ACCOUNT_ID"
        assert snap["observed_at"]
        assert snap["generation"] == 1
        assert len(snap["positions"]) == 1  # partial page captured, marked incomplete

        # Direct get_positions in live mode MUST raise instead of falling back to empty paper list
        bridge._send_raw_jsonrpc = MagicMock(side_effect=[page1, page2_err])
        with pytest.raises(BridgeConnectionError):
            bridge.get_positions("YOUR_RH_ACCOUNT_ID", nonzero=True)

    def test_live_positions_snapshot_complete_multipage_is_authoritative(self):
        bridge = _make_disconnected_live_bridge()
        page1 = {
            "result": {
                "structuredContent": {
                    "data": {
                        "results": [{"option_id": "live-inst-1", "chain_symbol": "SOFI", "quantity": "2"}],
                        "next": "https://api.robinhood.com/options/positions/?cursor=c2",
                    }
                }
            }
        }
        page2 = {
            "result": {
                "structuredContent": {
                    "data": {
                        "results": [{"option_id": "live-inst-2", "chain_symbol": "PLTR", "quantity": "1"}],
                        "next": None,
                    }
                }
            }
        }
        bridge._send_raw_jsonrpc = MagicMock(side_effect=[page1, page2])

        snap = bridge.get_positions_snapshot("YOUR_RH_ACCOUNT_ID", nonzero=True)
        assert snap["authoritative"] is True
        assert snap["complete"] is True
        assert snap["source"] == "live_broker"
        assert snap["pages_fetched"] == 2
        assert len(snap["positions"]) == 2

    def test_non_authoritative_or_partial_snapshots_preserve_all_db_positions_and_hwm(self, tmp_path, monkeypatch):
        test_db = tmp_path / "trading_memory.db"
        _seed_live_positions_db(test_db)
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))

        # 1. Empty paper/simulated snapshot -> MUST preserve both live rows and HWMs
        paper_meta = {
            "authoritative": False,
            "complete": True,
            "source": "paper",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 1,
        }
        res_paper = options_live_runner.sync_options_positions_to_db([], snapshot_meta=paper_meta, expected_account="YOUR_RH_ACCOUNT_ID")
        assert res_paper is False

        # 2. Interrupted partial live snapshot (complete=False) with only 1 of 2 positions -> MUST preserve pos-2 & HWM
        partial_meta = {
            "authoritative": False,
            "complete": False,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 2,
        }
        options_live_runner.sync_options_positions_to_db(
            [{"instrument_id": "live-inst-1", "symbol": "SOFI", "quantity": 2, "high_watermark": 1.42}],
            snapshot_meta=partial_meta,
            expected_account="YOUR_RH_ACCOUNT_ID",
        )

        # 3. Errored empty snapshot -> MUST preserve both rows
        err_meta = {
            "authoritative": False,
            "complete": False,
            "source": "error",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 3,
            "error": "Timeout on page 2",
        }
        options_live_runner.sync_options_positions_to_db([], snapshot_meta=err_meta, expected_account="YOUR_RH_ACCOUNT_ID")

        # 4. Wrong account authoritative snapshot -> MUST preserve both rows
        wrong_acct_meta = {
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "000000000",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 4,
        }
        options_live_runner.sync_options_positions_to_db([], snapshot_meta=wrong_acct_meta, expected_account="YOUR_RH_ACCOUNT_ID")

        with sqlite3.connect(test_db) as conn:
            rows = conn.execute(
                "SELECT instrument_id, high_watermark FROM options_positions ORDER BY instrument_id"
            ).fetchall()
        assert rows == [("live-inst-1", 1.42), ("live-inst-2", 0.8)]

        # 5. Authoritative, complete, account-scoped live snapshot with 0 open positions -> cleanly reconciles & logs metadata
        auth_empty_meta = {
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 5,
        }
        ok = options_live_runner.sync_options_positions_to_db([], snapshot_meta=auth_empty_meta, expected_account="YOUR_RH_ACCOUNT_ID")
        assert ok is True
        with sqlite3.connect(test_db) as conn:
            assert conn.execute("SELECT COUNT(*) FROM options_positions").fetchone()[0] == 0
            snap_row = conn.execute(
                "SELECT account_number, source, authoritative, complete, generation FROM options_positions_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
        assert snap_row == ("YOUR_RH_ACCOUNT_ID", "live_broker", 1, 1, "5")


# =============================================================================
# 2. Standalone Live Scanner Synthetic Quote Fabrication & Final Order Gate
# =============================================================================

class TestLiveProvenanceAndSyntheticQuoteRejection:
    def test_live_bridge_get_equity_quote_never_returns_synthetic_feed_spot(self):
        bridge = _make_disconnected_live_bridge()
        # Attach a synthetic feed to prove live mode NEVER touches it
        bridge.feed = MagicMock()
        bridge.feed._get_ticker_meta.return_value = {"spot": 15.0}
        bridge._send_raw_jsonrpc = MagicMock(return_value={"result": {"structuredContent": {"data": {"results": []}}}})

        with pytest.raises(BridgeConnectionError):
            bridge.get_equity_quote("SOFI")
        bridge.feed._get_ticker_meta.assert_not_called()

        # When live MCP returns a real quote, provenance tags must be live_broker / is_synthetic=False
        ts = datetime.now(timezone.utc).isoformat()
        bridge._send_raw_jsonrpc = MagicMock(
            return_value={
                "result": {
                    "structuredContent": {
                        "data": {
                            "results": [
                                {
                                    "quote": {
                                        "symbol": "SOFI",
                                        "last_trade_price": "11.25",
                                        "bid_price": "11.24",
                                        "ask_price": "11.26",
                                        "updated_at": ts,
                                    }
                                }
                            ]
                        }
                    }
                }
            }
        )
        eq = bridge.get_equity_quote("SOFI")
        assert eq["quote_source"] == "live_broker"
        assert eq["is_synthetic"] is False
        assert eq["observed_at"] == ts
        assert float(eq["last_trade_price"]) == pytest.approx(11.25)

    def test_live_radar_scanner_never_fabricates_iv_or_falls_back_to_sim_in_live_mode(self):
        live_bridge = MagicMock()
        live_bridge.is_live = True
        live_bridge.active_mode = "live"
        live_bridge.requested_mode = "live"
        live_bridge.feed = None
        now_iso = datetime.now(timezone.utc).isoformat()
        live_bridge.get_equity_quote.return_value = {
            "symbol": "SOFI",
            "last_trade_price": "10.00",
            "bid_price": "9.99",
            "ask_price": "10.01",
            "updated_at": now_iso,
            "observed_at": now_iso,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        live_bridge.get_order_book.return_value = OrderBookSnapshot(
            symbol="SOFI", timestamp=now_iso, bids=((9.99, 1000.0),), asks=((10.01, 500.0),)
        )
        live_bridge.get_equity_positions.return_value = []
        # Return a REAL contract ID, but NO live option quote for it!
        real_contract = OptionContract(
            contract_id="real-rh-uuid-1234",
            chain_id="real-chain-1",
            symbol="SOFI",
            strike_price=9.50,
            expiration_date=(date.today() + timedelta(days=21)).isoformat(),
            option_type="put",
        )
        live_bridge.get_instruments.return_value = [real_contract]
        live_bridge.get_quotes.return_value = []  # Missing quote!

        scanner = LiveRadarScanner(
            bridge=live_bridge,
            osint_radar=MagicMock(investigate_ticker=MagicMock(return_value=MagicMock(risk_veto=False, composite_bias=0.0, contracts=[], filings=[]))),
        )
        # Must NOT fabricate IV=0.45 / OI=100 onto real-rh-uuid-1234 AND must NOT fall back to sim!
        cands = scanner.scan_live_radar(tickers=["SOFI"], min_pop=0.50, max_strike=12.0, top_n=3, strategy="level2")
        assert cands == []

    def test_order_boundary_rejects_synthetic_stale_missing_leg_and_disconnected_zero_placements(self):
        now_utc = datetime.now(timezone.utc)
        fresh_ts = now_utc.isoformat()
        stale_ts = (now_utc - timedelta(minutes=10)).isoformat()

        good_cand = {
            "symbol": "SOFI",
            "contract_id": "real-cid-1",
            "strategy_name": "wheel_csp",
            "option_type": "put",
            "quote_source": "live_broker",
            "is_synthetic": False,
            "bid": 0.40,
            "ask": 0.42,
            "mark": 0.41,
        }

        # 1. Disconnected bridge
        disc_bridge = MagicMock(is_live=False, active_mode="sim")
        ok, reason, _ = options_live_runner.validate_live_candidate_for_execution(good_cand, disc_bridge, now_utc=now_utc)
        assert not ok
        assert "disconnected" in reason or "not_live" in reason

        # 2. Synthetic candidate
        live_bridge = MagicMock(is_live=True, active_mode="live")
        synth_cand = dict(good_cand, is_synthetic=True, quote_source="synthetic_feed")
        ok, reason, _ = options_live_runner.validate_live_candidate_for_execution(synth_cand, live_bridge, now_utc=now_utc)
        assert not ok
        assert "synthetic" in reason

        # 3. Missing leg in multi-leg candidate
        missing_leg_cand = dict(good_cand, legs=[{"option_id": "leg-1", "side": "sell"}, {"option_id": "", "side": "buy"}])
        ok, reason, _ = options_live_runner.validate_live_candidate_for_execution(missing_leg_cand, live_bridge, now_utc=now_utc)
        assert not ok
        assert "missing_leg" in reason

        # 4. Live bridge returns synthetic underlying quote
        live_bridge.get_equity_quote.return_value = {
            "symbol": "SOFI", "last_trade_price": "10.00", "quote_source": "synthetic_feed", "is_synthetic": True, "observed_at": fresh_ts
        }
        ok, reason, _ = options_live_runner.validate_live_candidate_for_execution(good_cand, live_bridge, now_utc=now_utc)
        assert not ok
        assert "synthetic" in reason

        # 5. Live underlying OK, but option quote is stale
        live_bridge.get_equity_quote.return_value = {
            "symbol": "SOFI", "last_trade_price": "10.00", "quote_source": "live_broker", "is_synthetic": False, "observed_at": fresh_ts
        }
        stale_q = OptionQuote(
            contract_id="real-cid-1", bid=0.40, bid_size=10, ask=0.42, ask_size=10, mark=0.41,
            volume=100, open_interest=500, implied_volatility=0.45, delta=-0.25, gamma=0.05,
            theta=-0.01, vega=0.05, rho=-0.01, updated_at=stale_ts, quote_source="live_broker",
            is_synthetic=False, observed_at=stale_ts,
        )
        live_bridge.get_quotes.return_value = [stale_q]
        ok, reason, _ = options_live_runner.validate_live_candidate_for_execution(good_cand, live_bridge, now_utc=now_utc)
        assert not ok
        assert "stale" in reason

        # 6. Fresh live underlying + fresh live uncrossed option quote -> PASSES
        fresh_q = OptionQuote(
            contract_id="real-cid-1", bid=0.40, bid_size=10, ask=0.42, ask_size=10, mark=0.41,
            volume=100, open_interest=500, implied_volatility=0.45, delta=-0.25, gamma=0.05,
            theta=-0.01, vega=0.05, rho=-0.01, updated_at=fresh_ts, quote_source="live_broker",
            is_synthetic=False, observed_at=fresh_ts,
        )
        live_bridge.get_quotes.return_value = [fresh_q]
        ok, reason, refreshed = options_live_runner.validate_live_candidate_for_execution(good_cand, live_bridge, now_utc=now_utc)
        assert ok is True
        assert reason == "ok"
        assert refreshed["bid"] == 0.40
        assert refreshed["ask"] == 0.42
        live_bridge.place_order.assert_not_called()


# =============================================================================
# 3. Short-Option Exits Using Side-Specific Arithmetic & Protective Hard Stop
# =============================================================================

class TestShortOptionExitArithmetic:
    def test_short_option_adverse_jump_is_loss_and_triggers_hard_stop(self):
        now_et = datetime(2026, 12, 2, 11, 0, tzinfo=timezone(timedelta(hours=-5)))
        # Short opened at $1.00, repricing to $1.40 bid / $1.45 ask (mark $1.425) -> -45% LOSS!
        res = options_live_runner.evaluate_option_position_exit(
            side="short",
            avg_open=1.00,
            bid=1.40,
            ask=1.45,
            mark=1.425,
            prev_hwm=1.00,
            dte_days=20,
            exp_date="2026-12-22",
            now_et=now_et,
            calib_opt_tp=35.0,
            calib_opt_dip=12.0,
            calib_opt_sl=30.0,
        )
        assert res["is_short"] is True
        assert res["exec_mark"] == pytest.approx(1.45)  # Buy-to-close uses ASK
        assert res["exec_pnl_pct"] == pytest.approx(-45.0, abs=1e-4)  # -45% LOSS, NOT +40% gain!
        assert res["exit_reason"] is not None
        assert "Hard Stop" in res["exit_reason"]
        assert "Take-Profit" not in res["exit_reason"]
        assert res["close_side"] == "buy"
        assert res["close_dir"] == "debit"
        assert res["exit_price"] == pytest.approx(1.45)

    def test_short_option_decay_triggers_take_profit_at_ask(self):
        now_et = datetime(2026, 12, 2, 11, 0, tzinfo=timezone(timedelta(hours=-5)))
        # Short opened at $1.00 decays to $0.56 bid / $0.60 ask -> +40% gain (>= +38% target for 20 DTE)
        res = options_live_runner.evaluate_option_position_exit(
            side="short",
            avg_open=1.00,
            bid=0.56,
            ask=0.60,
            mark=0.58,
            prev_hwm=1.00,
            dte_days=20,
            exp_date="2026-12-22",
            now_et=now_et,
        )
        assert res["exec_pnl_pct"] == pytest.approx(40.0, abs=1e-4)
        assert res["exit_reason"] is not None
        assert "Take-Profit" in res["exit_reason"]
        assert res["exit_price"] == pytest.approx(0.60)
        assert res["close_side"] == "buy"

    def test_short_option_widening_spread_guards_hard_stop(self):
        now_et = datetime(2026, 12, 2, 11, 0, tzinfo=timezone(timedelta(hours=-5)))
        # Extreme wide spread (bid=0.50, ask=1.50 -> 100% spread) should NOT false-stop
        res = options_live_runner.evaluate_option_position_exit(
            side="short",
            avg_open=1.00,
            bid=0.50,
            ask=1.50,
            mark=1.00,
            prev_hwm=1.00,
            dte_days=20,
            exp_date="2026-12-22",
            now_et=now_et,
        )
        assert res["spread_ok"] is False
        assert res["exit_reason"] is None

    def test_long_option_hard_stop_uses_bid(self):
        now_et = datetime(2026, 12, 2, 11, 0, tzinfo=timezone(timedelta(hours=-5)))
        res = options_live_runner.evaluate_option_position_exit(
            side="long",
            avg_open=1.00,
            bid=0.65,
            ask=0.69,
            mark=0.67,
            prev_hwm=1.00,
            dte_days=20,
            exp_date="2026-12-22",
            now_et=now_et,
        )
        assert res["exec_mark"] == pytest.approx(0.65)
        assert res["exec_pnl_pct"] == pytest.approx(-35.0, abs=1e-4)
        assert "Hard Stop" in res["exit_reason"]
        assert res["close_side"] == "sell"
        assert res["close_dir"] == "credit"


# =============================================================================
# 4. Order Acknowledgements, Contract Matching, Campaign HWM & Fast Tactical State
# =============================================================================

class TestOrderLifecycleAndMatching:
    def test_options_missing_broker_id_and_partial_close_contract_matching(self, tmp_path, monkeypatch):
        test_db = tmp_path / "opt_lifecycle.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))

        # 1. Missing fill price on non-filled order -> extract_broker_fill_price returns None (NEVER limit price!)
        assert options_live_runner.extract_broker_fill_price({"price": "1.25", "state": "confirmed"}, "confirmed") is None
        assert options_live_runner.extract_broker_fill_price({"average_fill_price": "1.22", "state": "filled"}, "filled") == pytest.approx(1.22)

        # 2. Record two open lots sharing symbol/expiry/strike: one CALL (qty 3) and one PUT (qty 2)
        options_live_runner.record_option_trade({
            "order_id": "ord-open-call",
            "broker_order_id": "ord-open-call",
            "ref_id": "ref-1",
            "instrument_id": "inst-call-10",
            "symbol": "SOFI",
            "strategy": "momentum_call",
            "option_type": "call",
            "strike": 10.0,
            "expiration_date": "2026-12-18",
            "side": "buy",
            "position_effect": "open",
            "quantity": 3,
            "remaining_quantity": 3,
            "limit_price": 0.50,
            "fill_price": 0.49,
            "direction": "debit",
            "status": "filled",
            "created_at": "2026-12-01T15:00:00+00:00",
            "closed_at": None,
            "realized_pnl": 0.0,
        }, db_path=str(test_db))
        options_live_runner.record_option_trade({
            "order_id": "ord-open-put",
            "broker_order_id": "ord-open-put",
            "ref_id": "ref-2",
            "instrument_id": "inst-put-10",
            "symbol": "SOFI",
            "strategy": "momentum_put",
            "option_type": "put",
            "strike": 10.0,
            "expiration_date": "2026-12-18",
            "side": "buy",
            "position_effect": "open",
            "quantity": 2,
            "remaining_quantity": 2,
            "limit_price": 0.55,
            "fill_price": 0.54,
            "direction": "debit",
            "status": "filled",
            "created_at": "2026-12-01T15:05:00+00:00",
            "closed_at": None,
            "realized_pnl": 0.0,
        }, db_path=str(test_db))

        # 3. Cancelled / confirmed close MUST close 0 contracts
        assert options_live_runner.apply_option_close_fill_to_db(
            str(test_db), "inst-call-10", "SOFI", "call", 10.0, "2026-12-18", closed_qty=3, order_state="confirmed"
        ) == 0

        # 4. Partial fill of 1 call contract decrements call remaining_quantity 3 -> 2, leaves call open and put untouched!
        matched = options_live_runner.apply_option_close_fill_to_db(
            str(test_db), "inst-call-10", "SOFI", "call", 10.0, "2026-12-18", closed_qty=1, order_state="partially_filled"
        )
        assert matched == 1
        with sqlite3.connect(test_db) as conn:
            call_row = conn.execute("SELECT remaining_quantity, closed_at FROM options_trades WHERE order_id = 'ord-open-call'").fetchone()
            put_row = conn.execute("SELECT remaining_quantity, closed_at FROM options_trades WHERE order_id = 'ord-open-put'").fetchone()
        assert call_row[0] == 2 and call_row[1] is None
        assert put_row[0] == 2 and put_row[1] is None

        # 5. Filling remaining 2 call contracts closes ONLY the call lot, leaving the put at same strike/expiry untouched!
        matched2 = options_live_runner.apply_option_close_fill_to_db(
            str(test_db), "inst-call-10", "SOFI", "call", 10.0, "2026-12-18", closed_qty=2, order_state="filled"
        )
        assert matched2 == 2
        with sqlite3.connect(test_db) as conn:
            call_row = conn.execute("SELECT remaining_quantity, closed_at FROM options_trades WHERE order_id = 'ord-open-call'").fetchone()
            put_row = conn.execute("SELECT remaining_quantity, closed_at FROM options_trades WHERE order_id = 'ord-open-put'").fetchone()
        assert call_row[0] == 0 and call_row[1] is not None
        assert put_row[0] == 2 and put_row[1] is None

    def test_campaign_runner_hwm_preserved_until_confirmed_fill_reduces_shares_to_zero(self, tmp_path):
        db_path = str(tmp_path / "campaign.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE position_highs (symbol TEXT PRIMARY KEY, peak_price REAL, updated_at TEXT)")
            conn.execute("INSERT INTO position_highs VALUES ('NVDA', 150.0, '2026-12-01T15:00:00Z')")
            conn.commit()

        # Queued, confirmed, cancelled, rejected sells MUST preserve position_highs!
        for st in ("queued", "confirmed", "unconfirmed", "pending", "cancelled", "rejected", "unknown"):
            res = campaign_runner.reconcile_sell_order_watermark(
                db_path=db_path,
                symbol="NVDA",
                held_shares=10.0,
                sell_order={"state": st, "id": f"ord-{st}"},
                fallback_exec_shares=10.0,
            )
            assert res["watermark_deleted"] is False
            assert res["remaining_shares"] == pytest.approx(10.0)
            with sqlite3.connect(db_path) as conn:
                row = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'NVDA'").fetchone()
            assert row == (150.0,), f"HWM was erroneously deleted on state={st}"

        # Partial fill (4 of 10 shares) MUST preserve position_highs!
        res_part = campaign_runner.reconcile_sell_order_watermark(
            db_path=db_path,
            symbol="NVDA",
            held_shares=10.0,
            sell_order={"state": "partially_filled", "cumulative_quantity": "4"},
            fallback_exec_shares=10.0,
        )
        assert res_part["watermark_deleted"] is False
        assert res_part["remaining_shares"] == pytest.approx(6.0)

        # Confirmed FULL fill reducing remaining shares to 0 deletes position_highs!
        res_fill = campaign_runner.reconcile_sell_order_watermark(
            db_path=db_path,
            symbol="NVDA",
            held_shares=6.0,
            sell_order={"state": "filled", "cumulative_quantity": "6"},
            fallback_exec_shares=6.0,
        )
        assert res_fill["watermark_deleted"] is True
        assert res_fill["remaining_shares"] == pytest.approx(0.0)
        with sqlite3.connect(db_path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM position_highs WHERE symbol = 'NVDA'").fetchone()[0] == 0

    def test_fast_tactical_pending_vs_filled_lifecycle_separation(self, tmp_path, monkeypatch):
        import engine.fast_tactical_engine as fte_mod

        test_db = tmp_path / "tactical.db"
        monkeypatch.setattr(fte_mod, "DB_PATH", str(test_db))

        mock_bridge = MagicMock()
        mock_bridge.call_tool.return_value = {
            "structuredContent": {"data": {"results": [{"quote": {"symbol": "SOFI", "last_trade_price": "12.00"}}]}}
        }
        eng = FastTacticalEngine(bridge=mock_bridge)
        eng.monitor = MagicMock()
        eng.monitor.get_portfolio_status.return_value = {
            "cash": 150.0,
            "buying_power": 150.0,
            "positions": {"SOFI": {"shares": 5.0}},
        }
        # Seed an open position hitting take profit ($12.00 >= $11.00)
        eng.record_experimental_position("SOFI", 5.0, 10.0, 11.0, 9.5)

        # 1. Sell returns unverified 'confirmed' (NOT filled) -> holding MUST remain in experimental_positions!
        eng.executor = MagicMock()
        eng.executor.execute_sell.return_value = {"order_id": "ord-sell-pending", "state": "confirmed"}
        eng.screen_fast_candidates = MagicMock(return_value=[])
        res = eng.execute_fast_cycle()
        assert "SOFI" in res["open_positions"]
        assert "ord-sell-pending" in res["pending_orders"]
        assert res["harvested"] == []

        # 2. Sell returns 'rejected' -> holding MUST still remain!
        eng.remove_pending_order("ord-sell-pending")
        eng.executor.execute_sell.return_value = {"order_id": "ord-sell-rej", "state": "rejected"}
        res2 = eng.execute_fast_cycle()
        assert "SOFI" in res2["open_positions"]

        # 3. Sell returns 'filled' -> holding cleanly removed!
        eng.executor.execute_sell.return_value = {"order_id": "ord-sell-fill", "state": "filled", "cumulative_quantity": "5", "average_price": "12.00"}
        res3 = eng.execute_fast_cycle()
        assert "SOFI" not in res3["open_positions"]
        assert len(res3["harvested"]) == 1

        # 4. Buy returns 'confirmed' (unfilled ack) -> tracked ONLY in pending_orders, NOT experimental_positions!
        eng.monitor.get_portfolio_status.return_value = {"cash": 150.0, "buying_power": 150.0, "positions": {}}
        eng.screen_fast_candidates = MagicMock(return_value=["HOOD"])
        eng.evaluate_and_rank_candidates = MagicMock(return_value=[{
            "symbol": "HOOD",
            "current_price": 20.0,
            "tactical_score": 55.0,
            "prob_burst": 0.65,
            "order_flow_imbalance": 0.40,
            "fast_tp_price": 20.50,
            "fast_tp_pct": 2.5,
            "fast_sl_price": 19.60,
            "fast_sl_pct": 2.0,
            "observed_tick_count": 8,
            "insufficient_ticks": False,
            "checkpoint_loaded": True,
            "calibrated": True,
        }])
        eng.executor.execute_buy.return_value = {"order_id": "ord-buy-ack", "state": "confirmed"}
        res4 = eng.execute_fast_cycle()
        assert "HOOD" not in res4["open_positions"]
        assert "ord-buy-ack" in res4["pending_orders"]


# =============================================================================
# 5. Strategy Direction Preservation, Covered Call Equity Check & Collar Fix
# =============================================================================

class TestStrategyDirectionAndCollarIntegrity:
    def test_scanner_covered_call_checks_equity_positions_not_option_positions(self):
        live_bridge = MagicMock()
        live_bridge.is_live = True
        live_bridge.active_mode = "live"
        live_bridge.feed = None
        now_iso = datetime.now(timezone.utc).isoformat()
        live_bridge.get_equity_quote.return_value = {
            "symbol": "SOFI", "last_trade_price": "10.00", "bid_price": "9.99", "ask_price": "10.01",
            "updated_at": now_iso, "observed_at": now_iso, "quote_source": "live_broker", "is_synthetic": False,
        }
        live_bridge.get_order_book.return_value = OrderBookSnapshot("SOFI", now_iso, ((9.99, 1000.0),), ((10.01, 1000.0),))
        exp = (date.today() + timedelta(days=25)).isoformat()
        call_c = OptionContract("cid-cc-1", "ch-1", "SOFI", 10.50, exp, "call")
        call_q = OptionQuote(
            contract_id="cid-cc-1", bid=0.45, bid_size=50, ask=0.48, ask_size=50, mark=0.465,
            volume=500, open_interest=2000, implied_volatility=0.50, delta=0.30, gamma=0.06,
            theta=-0.01, vega=0.04, rho=0.01, updated_at=now_iso, quote_source="live_broker",
            is_synthetic=False, observed_at=now_iso,
        )
        live_bridge.get_instruments.return_value = [call_c]
        live_bridge.get_quotes.return_value = [call_q]

        # Bridge holds 100 OPTION contracts, but ZERO equity shares!
        live_bridge.get_positions.return_value = [{"symbol": "SOFI", "option_id": "opt-1", "quantity": 100, "asset_type": "option"}]
        live_bridge.get_equity_positions.return_value = []

        scanner = LiveRadarScanner(
            bridge=live_bridge,
            osint_radar=MagicMock(investigate_ticker=MagicMock(return_value=MagicMock(risk_veto=False, composite_bias=0.0, contracts=[], filings=[]))),
        )
        cands_no_eq = scanner.scan_live_radar(tickers=["SOFI"], min_pop=0.50, max_strike=12.0, top_n=3, strategy="wheel_cc")
        assert cands_no_eq == []

        # Now hold 100 uncommitted EQUITY shares -> wheel_cc candidate generated with sell_to_open / credit!
        live_bridge.get_equity_positions.return_value = [{"symbol": "SOFI", "shares": 100, "shares_locked": 0, "cost_basis": 9.50, "asset_type": "equity"}]
        cands_with_eq = scanner.scan_live_radar(tickers=["SOFI"], min_pop=0.50, max_strike=12.0, top_n=3, strategy="wheel_cc")
        assert len(cands_with_eq) == 1
        assert cands_with_eq[0]["strategy_name"] == "wheel_cc"
        assert cands_with_eq[0]["side"] == "sell"
        assert cands_with_eq[0]["direction"] == "credit"
        assert cands_with_eq[0]["position_effect"] == "open"

    def test_build_option_order_preserves_cc_csp_and_protective_put_directions(self):
        # 1. Covered Call -> MUST be sell_to_open credit (NEVER buy_to_open!), negative option delta
        cc_cand = {
            "strategy_name": "wheel_cc",
            "symbol": "SOFI",
            "option_type": "call",
            "contract_id": "cid-cc",
            "delta": 0.30,
            "bid": 0.45,
            "ask": 0.48,
            "mark": 0.46,
            "direction": "credit",
            "legs": [{"option_id": "cid-cc", "side": "sell", "position_effect": "open", "ratio_quantity": 1}],
        }
        built_cc = options_live_runner.build_option_order_from_candidate(cc_cand, equity_shares=100.0)
        assert built_cc["side"] == "sell"
        assert built_cc["direction"] == "credit"
        assert built_cc["payload"].legs[0].side == "sell"
        assert built_cc["payload"].legs[0].position_effect == "open"
        assert built_cc["signed_option_delta"] == pytest.approx(-0.30)
        assert built_cc["net_delta"] == pytest.approx(70.0)

        # Covered call without 100 equity shares MUST be rejected
        with pytest.raises(ValueError):
            options_live_runner.build_option_order_from_candidate(cc_cand, equity_shares=50.0)

        # 2. Short Put (wheel_csp) on held equity -> MUST stay sell_to_open credit & NEVER be labeled protective collar!
        csp_cand = {
            "strategy_name": "wheel_csp",
            "symbol": "SOFI",
            "option_type": "put",
            "contract_id": "cid-csp",
            "delta": -0.30,
            "bid": 0.40,
            "ask": 0.42,
            "mark": 0.41,
            "direction": "credit",
            "legs": [{"option_id": "cid-csp", "side": "sell", "position_effect": "open", "ratio_quantity": 1}],
        }
        built_csp = options_live_runner.build_option_order_from_candidate(csp_cand, equity_shares=100.0)
        assert built_csp["strategy_name"] == "wheel_csp"
        assert "collar" not in built_csp["strategy_name"]
        assert built_csp["side"] == "sell"
        assert built_csp["direction"] == "credit"
        assert built_csp["signed_option_delta"] == pytest.approx(+0.30)  # Short put ADDS bullish/downside risk!
        assert built_csp["net_delta"] == pytest.approx(130.0)

        # 3. Long Protective Put on held equity -> buy_to_open debit, reduces net delta!
        prot_put_cand = {
            "strategy_name": "momentum_put",
            "symbol": "SOFI",
            "option_type": "put",
            "contract_id": "cid-pput",
            "delta": -0.35,
            "bid": 0.50,
            "ask": 0.52,
            "mark": 0.51,
            "direction": "debit",
            "legs": [{"option_id": "cid-pput", "side": "buy", "position_effect": "open", "ratio_quantity": 1}],
        }
        built_pp = options_live_runner.build_option_order_from_candidate(prot_put_cand, equity_shares=100.0)
        assert built_pp["side"] == "buy"
        assert built_pp["direction"] == "debit"
        assert built_pp["strategy_name"] == "protective_put"
        assert built_pp["signed_option_delta"] == pytest.approx(-0.35)
        assert built_pp["net_delta"] == pytest.approx(65.0)


# =============================================================================
# 6. Standalone Scanner Probability vs EV Payoff
# =============================================================================

class TestScannerProbabilityAndEvPayoff:
    def test_100_call_bought_for_3_expiring_at_101_is_itm_yet_loses_200(self):
        cand = {
            "strategy_name": "momentum_call",
            "option_type": "call",
            "direction": "debit",
            "strike": 100.0,
            "ask": 3.00,
            "bid": 2.90,
            "mark": 2.95,
        }
        metrics = evaluate_candidate_path_payoff(cand, terminal_prices=[101.0])
        assert metrics["prob_itm"] == pytest.approx(1.0)
        assert metrics["prob_exercise"] == pytest.approx(1.0)
        assert metrics["prob_profit"] == pytest.approx(0.0)
        assert metrics["expected_value"] == pytest.approx(-200.0)

    def test_path_ev_and_distinct_prob_itm_vs_prob_profit_across_distribution(self):
        cand = {
            "strategy_name": "momentum_call",
            "option_type": "call",
            "direction": "debit",
            "strike": 100.0,
            "ask": 3.00,
        }
        # Payoffs at [95, 101, 105, 110]: [0, 1, 5, 10] -> net PnLs: [-300, -200, +200, +700] -> mean = +100.0
        metrics = evaluate_candidate_path_payoff(cand, terminal_prices=[95.0, 101.0, 105.0, 110.0])
        assert metrics["prob_itm"] == pytest.approx(0.75)
        assert metrics["prob_profit"] == pytest.approx(0.50)
        assert metrics["expected_value"] == pytest.approx(100.0)

        # Short put CSP: strike $10, credit $0.50, terminal [9.0, 9.75, 10.5]
        # Payoffs: [1.0, 0.25, 0.0] -> PnLs: [-50, +25, +50] -> mean = +8.33, prob_itm = 2/3, prob_profit = 2/3
        csp = {
            "strategy_name": "wheel_csp",
            "option_type": "put",
            "direction": "credit",
            "strike": 10.0,
            "bid": 0.50,
        }
        csp_metrics = evaluate_candidate_path_payoff(csp, terminal_prices=[9.0, 9.75, 10.5])
        assert csp_metrics["prob_itm"] == pytest.approx(2.0 / 3.0, abs=1e-4)
        assert csp_metrics["prob_profit"] == pytest.approx(2.0 / 3.0, abs=1e-4)
        assert csp_metrics["expected_value"] == pytest.approx(8.33, abs=0.02)


# =============================================================================
# 7. Fast Tactical Real Tick Buffer & Untrained Zero-Shot GPU Model Gate
# =============================================================================

class TestFastTacticalTicksAndZeroShotGate:
    def test_fast_tactical_uses_real_tick_buffer_no_fabrication(self, tmp_path, monkeypatch):
        import engine.fast_tactical_engine as fte_mod

        test_db = tmp_path / "ticks.db"
        monkeypatch.setattr(fte_mod, "DB_PATH", str(test_db))

        mock_bridge = MagicMock()
        quote_payload = {
            "structuredContent": {
                "data": {
                    "results": [
                        {
                            "quote": {
                                "symbol": "SOFI",
                                "last_trade_price": "11.00",
                                "bid_price": "10.99",
                                "ask_price": "11.01",
                                "previous_close": "10.00",  # +10% daily move should NOT fabricate volume/catalyst!
                                "venue_last_trade_time": "2026-12-02T14:30:00Z",
                            }
                        }
                    ]
                }
            }
        }
        mock_bridge.call_tool.side_effect = lambda name, args: (
            quote_payload if name == "get_equity_quotes" else {"structuredContent": {"data": {"books": []}}}
        )

        eng = FastTacticalEngine(bridge=mock_bridge, min_required_ticks=5)
        evals = eng.evaluate_and_rank_candidates(["SOFI"])
        assert len(evals) == 1
        e0 = evals[0]
        # Single quote MUST NOT manufacture 8 synthetic ticks, catalyst, or volume surge!
        assert e0["observed_tick_count"] == 1
        assert e0["insufficient_ticks"] is True
        assert e0["catalyst_available"] is False
        assert e0["volume_available"] is False
        assert e0["checkpoint_loaded"] is False
        assert e0["calibrated"] is False

        # Repeating the exact same timestamped quote does NOT fabricate a second tick
        evals_dup = eng.evaluate_and_rank_candidates(["SOFI"])
        assert evals_dup[0]["observed_tick_count"] == 1

        # Feeding 4 more distinct timestamped real ticks with volume satisfies buffer threshold
        for i in range(1, 5):
            eng.record_observed_tick(
                "SOFI",
                price=11.00 + 0.05 * i,
                bid=10.99 + 0.05 * i,
                ask=11.01 + 0.05 * i,
                volume=1000.0 * (i + 1),
                observed_at=f"2026-12-02T14:3{i}:00Z",
            )
        assert len(eng.get_observed_ticks("SOFI")) == 5

    def test_jav_zeroshot_gates_untrained_neural_head_and_enforces_cpu_gpu_parity(self, tmp_path):
        book = {
            "bids": [{"price": "15.24", "quantity": "5000"}],
            "asks": [{"price": "15.25", "quantity": "1500"}],
        }
        px_series = [15.10, 15.12, 15.11, 15.16, 15.22, 15.25]

        # 1. No checkpoint -> MUST NOT run randomly initialized neural model!
        eng_cpu = JAVZeroShotEngine(device="cpu", checkpoint_path=None)
        res_cpu = eng_cpu.evaluate_ticker_zeroshot("SOFI", 15.25, px_series, book)
        assert res_cpu["checkpoint_loaded"] is False
        assert res_cpu["calibrated"] is False
        assert res_cpu["neural_inference_used"] is False
        assert res_cpu["model_mode"] == "analytical_uncalibrated_fallback"

        if HAS_TORCH:
            import torch

            # 2. Uncalibrated checkpoint MUST be rejected
            bad_ckpt = str(tmp_path / "uncalibrated.pt")
            net = JAVZeroShotNetwork()
            save_calibrated_checkpoint(net, bad_ckpt, calibration={"calibrated": False, "sample_count": 100, "brier_score": 0.20})
            eng_bad = JAVZeroShotEngine(device="cpu", checkpoint_path=bad_ckpt)
            assert eng_bad.checkpoint_loaded is False
            assert eng_bad.calibrated is False
            assert eng_bad.neural_inference_enabled is False

            # 3. Verified calibrated checkpoint -> accepted & deterministic CPU/GPU parity!
            good_ckpt = str(tmp_path / "calibrated.pt")
            save_calibrated_checkpoint(
                net,
                good_ckpt,
                calibration={"calibrated": True, "sample_count": 250, "brier_score": 0.14, "calibration_method": "isotonic"},
                checkpoint_id="jav-cal-v1",
            )
            eng_cal_cpu = JAVZeroShotEngine(device="cpu", checkpoint_path=good_ckpt)
            assert eng_cal_cpu.checkpoint_loaded is True
            assert eng_cal_cpu.calibrated is True
            seq_feats = [[0.1 * (i + j) for j in range(12)] for i in range(4)]
            r_cpu_1 = eng_cal_cpu.evaluate_ticker_zeroshot("SOFI", 15.25, px_series, book, feature_sequence=seq_feats)
            r_cpu_2 = eng_cal_cpu.evaluate_ticker_zeroshot("SOFI", 15.25, px_series, book, feature_sequence=seq_feats)
            assert r_cpu_1["neural_inference_used"] is True
            assert r_cpu_1["checkpoint_id"] == "jav-cal-v1"
            assert r_cpu_1["prob_burst"] == pytest.approx(r_cpu_2["prob_burst"], abs=1e-6)

            if torch.cuda.is_available():
                eng_cal_gpu = JAVZeroShotEngine(device="cuda", checkpoint_path=good_ckpt)
                r_gpu = eng_cal_gpu.evaluate_ticker_zeroshot("SOFI", 15.25, px_series, book, feature_sequence=seq_feats)
                assert r_gpu["neural_inference_used"] is True
                assert r_gpu["prob_burst"] == pytest.approx(r_cpu_1["prob_burst"], abs=1e-4)
                assert r_gpu["expected_velocity_pct_hr"] == pytest.approx(r_cpu_1["expected_velocity_pct_hr"], abs=1e-2)
                assert r_gpu["fragility"] == pytest.approx(r_cpu_1["fragility"], abs=1e-4)

                # Also verify uncalibrated CPU vs CUDA parity (both use deterministic analytical fallback!)
                eng_uncal_gpu = JAVZeroShotEngine(device="cuda", checkpoint_path=None)
                r_uncal_gpu = eng_uncal_gpu.evaluate_ticker_zeroshot("SOFI", 15.25, px_series, book)
                assert r_uncal_gpu["neural_inference_used"] is False
                assert r_uncal_gpu["prob_burst"] == pytest.approx(res_cpu["prob_burst"], abs=1e-6)


# =============================================================================
# 8. Silent Subprocess RPC Timeout
# =============================================================================

class TestSilentSubprocessTimeout:
    def _spawn_silent_child(self) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def test_options_bridge_silent_subprocess_times_out_within_deadline(self):
        bridge = _make_disconnected_live_bridge()
        bridge.proc = self._spawn_silent_child()
        try:
            t0 = time.monotonic()
            with pytest.raises(BridgeTimeoutError) as exc_info:
                bridge._send_raw_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}}, timeout=0.35)
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, f"Silent subprocess hung for {elapsed:.2f}s"
            assert exc_info.value.state == "unknown"

            # place_order on timeout returns explicit 'unknown' state within deadline (never hangs or falls back to paper!)
            t1 = time.monotonic()
            res = bridge.place_order(
                OptionOrderPayload(
                    account_number="YOUR_RH_ACCOUNT_ID",
                    legs=[OrderLeg("opt-1", "buy", "open", 1)],
                    quantity=1,
                    price=0.50,
                    chain_symbol="SOFI",
                ),
                timeout=0.35,
            )
            elapsed2 = time.monotonic() - t1
            assert elapsed2 < 2.0
            assert res["state"] == "unknown"
            assert res["timeout"] is True
            assert res["reconcile_required"] is True
        finally:
            bridge.close()

    def test_quant_analyzer_bridge_silent_subprocess_times_out_within_deadline(self):
        eq_bridge = object.__new__(EquityRobinhoodBridge)
        eq_bridge.proc = self._spawn_silent_child()
        eq_bridge.err_file = None
        eq_bridge.req_id = 0
        eq_bridge.rpc_timeout = 0.35
        eq_bridge._stdout_queue = None
        eq_bridge._stdout_queue_proc = None
        eq_bridge._stdout_reader_thread = None
        eq_bridge._rpc_lock = None
        eq_bridge.last_rpc_error = None
        try:
            t0 = time.monotonic()
            status = eq_bridge.call_tool_with_status("get_portfolio", {"account_number": "YOUR_RH_ACCOUNT_ID"}, timeout=0.35)
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, f"Equity bridge hung for {elapsed:.2f}s"
            assert status["ok"] is False
            assert status["timeout"] is True
            assert status["state"] == "unknown"
        finally:
            eq_bridge.close()


# =============================================================================
# 9. Standalone Backtester Fixes
# =============================================================================

class TestStandaloneBacktesterFixes:
    def test_level2_strategy_alias_executes_eligible_level2_trades_only(self, tmp_path):
        assert expand_strategy_mode("level2") == {"wheel", "momentum"}

        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=str(tmp_path), seed=42)
        spots = {"SOFI": 9.50, "HOOD": 10.50, "PLTR": 11.50, "F": 11.00}
        bt._phase_strategy_allocation(spots, "2026-01-05", strategy_mode="level2")
        assert len(bt.open_positions) > 0, "level2 allocation returned empty position list!"
        for pos in bt.open_positions:
            assert pos.strategy in {"wheel_csp", "wheel_cc", "momentum_call", "momentum_put"}
            assert "credit" not in pos.strategy  # No Level 3 spreads

        results = bt.run_backtest(days=45, initial_cash=1000.0, strategy="level2")
        assert results["strategy_mode"] == "level2"
        assert results["expanded_strategies"] == ["momentum", "wheel"]
        assert results["total_trades"] > 0
        for tr in results["trade_log"]:
            assert tr["strategy"] in {"wheel_csp", "wheel_cc", "momentum_call", "momentum_put"}

    def test_vertical_spread_mtm_and_early_harvest_preserve_protective_leg_and_cap_liability(self, tmp_path):
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=str(tmp_path), enable_friction=True)
        # $1-wide Bull Put Credit Spread ($10.00 short / $9.00 long), $0.30 credit -> max liability strictly <= $100!
        spread = SimulatedPosition(
            position_id="sprd-1",
            symbol="F",
            strategy="bull_put_credit",
            side="sell",
            option_type="put",
            strike=10.0,
            secondary_strike=9.0,
            dte=15,
            entry_date="2026-01-05",
            entry_price=0.30,
            current_mark=0.30,
            contracts=1,
            collateral_locked=70.0,
        )
        bt.cash = 1029.94  # $1000 + $30 credit - $0.06 (2-leg entry fee)
        bt.risk_guard.cash_balance = bt.cash
        bt.risk_guard.locked_cash = 70.0
        bt.open_positions = [spread]

        # Crash underlying to $4.00 (deep ITM by $6.00 on short leg!)
        crash_spots = {"F": 4.00, "SOFI": 9.5, "HOOD": 10.5, "PLTR": 11.5}
        bt._phase_market_open_mtm(crash_spots, "2026-01-06")

        # Mark MUST be capped at $1.00 spread width (NEVER $6.00 naked put!)
        assert spread.current_mark <= 1.00 + 1e-6
        eq_crash = bt._calculate_current_equity(crash_spots)
        # Net equity must stay >= $929.00 (loss bounded by $70 max risk), NOT collapse by $600 to $430!
        assert eq_crash >= 925.0, f"Vertical spread lost protective leg! Equity collapsed to {eq_crash}"

        # Now rally underlying so net spread decays <= 50% ($0.15) -> early harvest closes BOTH legs with 2-leg fee!
        rally_spots = {"F": 14.00, "SOFI": 9.5, "HOOD": 10.5, "PLTR": 11.5}
        with patch.object(bt, "reprice_option", side_effect=[0.12, 0.04]):
            bt._phase_market_open_mtm(rally_spots, "2026-01-07")
        assert len(bt.open_positions) == 0
        assert len(bt.closed_trades) == 1
        assert bt.closed_trades[0].exit_reason == "profit_harvest"
        assert bt.risk_guard.locked_cash == pytest.approx(0.0)

    def test_backtest_uses_nyse_weekday_sessions_and_persists_reproducibility_metadata(self, tmp_path):
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=str(tmp_path), seed=77)
        results = bt.run_backtest(days=90, initial_cash=1000.0, strategy="all")

        assert len(results["equity_curve"]) == 90
        dates = [datetime.strptime(row["date"], "%Y-%m-%d").date() for row in results["equity_curve"]]
        for d in dates:
            assert d.weekday() < 5, f"Backtest scheduled non-weekday session {d} (weekday={d.weekday()})"
            assert is_nyse_trading_session(d), f"Backtest scheduled NYSE holiday {d}"

        # Must NOT contain Saturday 2026-04-04, MLK Day 2026-01-19, Presidents' Day 2026-02-16, or Good Friday 2026-04-03
        date_set = set(dates)
        assert date(2026, 4, 4) not in date_set
        assert date(2026, 1, 19) not in date_set
        assert date(2026, 2, 16) not in date_set
        assert date(2026, 4, 3) not in date_set

        # Reproducibility provenance fields in result and exported report
        assert results["seed"] == 77
        assert len(results["input_series_hash"]) == 64
        assert results["calendar_mode"] == "nyse_trading_sessions"
        assert results["run_revision"]
        assert results["data_source"] == "synthetic_merton_mc"

        json_path, md_path = bt.export_backtest_report(results, output_dir=str(tmp_path))
        with open(json_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        assert saved["seed"] == 77
        assert saved["input_series_hash"] == results["input_series_hash"]
        assert saved["calendar_mode"] == "nyse_trading_sessions"
        assert saved["run_revision"] == results["run_revision"]
        md_text = Path(md_path).read_text(encoding="utf-8")
        assert results["input_series_hash"] in md_text
        assert "nyse_trading_sessions" in md_text


# =============================================================================
# 10. End-to-End run_options_cycle() Integration Checks
# =============================================================================

class TestRunOptionsCycleEndToEnd:
    def test_cycle_errored_snapshot_preserves_db_and_places_zero_orders(self, tmp_path, monkeypatch):
        test_db = tmp_path / "e2e_err_snap.db"
        _seed_live_positions_db(test_db)
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))

        class FakeErrBridge:
            is_live = True
            active_mode = "live"
            account_number = "YOUR_RH_ACCOUNT_ID"
            placed = []

            def get_portfolio(self, acct):
                return {"total_value": 4000.0, "equity_value": 2000.0, "cash": 1500.0, "buying_power": 1500.0}

            def get_positions_snapshot(self, acct, nonzero=True):
                return {
                    "positions": [],
                    "authoritative": False,
                    "complete": False,
                    "source": "error",
                    "account_number": acct,
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "generation": 1,
                    "error": "Interrupted page 2",
                }

            def get_orders(self, acct):
                return []

            def place_order(self, payload):
                self.placed.append(payload)
                return {}

            def close(self):
                pass

        fake_b = FakeErrBridge()
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=fake_b) as mock_cls, \
             patch("options_live_runner.is_regular_market_hours", return_value=True):
            options_live_runner.run_options_cycle()

        # Must construct explicitly in mode="live", live_orders_enabled=True
        _, kwargs = mock_cls.call_args
        assert kwargs.get("mode") == "live"
        assert kwargs.get("live_orders_enabled") is True
        assert fake_b.placed == []
        with sqlite3.connect(test_db) as conn:
            rows = conn.execute("SELECT instrument_id, high_watermark FROM options_positions ORDER BY instrument_id").fetchall()
        assert rows == [("live-inst-1", 1.42), ("live-inst-2", 0.8)]

    def test_cycle_short_adverse_jump_and_missing_broker_id_entry_handling(self, tmp_path, monkeypatch):
        test_db = tmp_path / "e2e_short_and_entry.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        now_iso = datetime.now(timezone.utc).isoformat()
        future_exp = (date.today() + timedelta(days=20)).isoformat()

        class FakeLiveBridge:
            is_live = True
            active_mode = "live"
            account_number = "YOUR_RH_ACCOUNT_ID"

            def __init__(self):
                self.placed = []

            def get_portfolio(self, acct):
                return {"total_value": 5000.0, "equity_value": 1500.0, "cash": 2500.0, "buying_power": 2500.0}

            def get_positions_snapshot(self, acct, nonzero=True):
                return {
                    "positions": [
                        {
                            "option_id": "short-put-1",
                            "chain_symbol": "SOFI",
                            "quantity": 1,
                            "average_open_price": 1.00,
                            "type": "short",
                            "option_type": "put",
                            "strike_price": 9.0,
                            "expiration_date": future_exp,
                        }
                    ],
                    "authoritative": True,
                    "complete": True,
                    "source": "live_broker",
                    "account_number": acct,
                    "observed_at": now_iso,
                    "generation": 1,
                }

            def get_orders(self, acct):
                return []

            def get_equity_positions(self, acct, nonzero=True):
                return [{"symbol": "HOOD", "shares": 100, "shares_locked": 0, "cost_basis": 18.0, "asset_type": "equity"}]

            def get_equity_quote(self, sym):
                return {
                    "symbol": sym,
                    "last_trade_price": "20.00",
                    "bid_price": "19.99",
                    "ask_price": "20.01",
                    "updated_at": now_iso,
                    "observed_at": now_iso,
                    "quote_source": "live_broker",
                    "is_synthetic": False,
                }

            def get_quotes(self, ids):
                if "short-put-1" in ids:
                    return [
                        OptionQuote(
                            contract_id="short-put-1", bid=1.40, bid_size=20, ask=1.45, ask_size=20, mark=1.425,
                            volume=200, open_interest=1000, implied_volatility=0.60, delta=-0.60, gamma=0.05,
                            theta=-0.02, vega=0.04, rho=-0.01, updated_at=now_iso, quote_source="live_broker",
                            is_synthetic=False, observed_at=now_iso,
                        )
                    ]
                if "hood-cc-1" in ids:
                    return [
                        OptionQuote(
                            contract_id="hood-cc-1", bid=0.50, bid_size=20, ask=0.52, ask_size=20, mark=0.51,
                            volume=300, open_interest=1000, implied_volatility=0.50, delta=0.30, gamma=0.05,
                            theta=-0.01, vega=0.04, rho=0.01, updated_at=now_iso, quote_source="live_broker",
                            is_synthetic=False, observed_at=now_iso,
                        )
                    ]
                return []

            def review_order(self, payload):
                return {"order_checks": {}}

            def place_order(self, payload):
                self.placed.append(payload)
                # For entry order (OptionOrderPayload), return empty dict missing broker id & state!
                if isinstance(payload, options_live_runner.OptionOrderPayload):
                    return {}
                return {"id": "ord-short-stop-1", "state": "filled"}

            def close(self):
                pass

        fake_b = FakeLiveBridge()
        cc_candidate = {
            "symbol": "HOOD",
            "strategy_name": "wheel_cc",
            "option_type": "call",
            "direction": "credit",
            "side": "sell",
            "legs": [{"option_id": "hood-cc-1", "side": "sell", "position_effect": "open", "ratio_quantity": 1}],
            "contract_id": "hood-cc-1",
            "strike": 21.0,
            "expiration_date": future_exp,
            "pop": 0.78,
            "expected_value": 25.0,
            "collateral_required": 100.0,
            "net_premium": 0.50,
            "bid": 0.50,
            "ask": 0.52,
            "mark": 0.51,
            "delta": 0.30,
            "iv": 0.50,
            "catalyst_score": 0.85,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = [cc_candidate]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=fake_b), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        # 1. First placed order: short put hard-stop buy-to-close @ ask $1.45
        assert len(fake_b.placed) == 2
        close_order = fake_b.placed[0]
        assert close_order["direction"] == "debit"
        assert close_order["price"] == "1.45"
        assert close_order["legs"][0]["side"] == "buy"
        assert close_order["legs"][0]["position_effect"] == "close"

        # 2. Second placed order: HOOD wheel_cc sell_to_open credit (NOT buy_to_open!)
        entry_order = fake_b.placed[1]
        assert isinstance(entry_order, options_live_runner.OptionOrderPayload)
        assert entry_order.legs[0].side == "sell"
        assert entry_order.legs[0].position_effect == "open"
        assert entry_order.direction == "credit"

        # 3. Entry order returned {} -> DB must record broker_order_id IS NULL, status == 'unknown', fill_price IS NULL!
        with sqlite3.connect(test_db) as conn:
            row = conn.execute(
                "SELECT order_id, broker_order_id, status, limit_price, fill_price, instrument_id FROM options_trades WHERE symbol = 'HOOD' AND position_effect = 'open'"
            ).fetchone()
        assert row is not None
        assert row[0].startswith("unacked:")
        assert row[1] is None
        assert row[2] == "unknown"
        assert row[3] == pytest.approx(0.50)
        assert row[4] is None  # NEVER records limit_price as fill_price!
        assert row[5] == "hood-cc-1"

