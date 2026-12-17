"""
Adversarial verification suite for Independent Review Finding #7 (#7a–#7e):
Standalone runner (`options_live_runner.py`), bridge (`rh_options_bridge.py`),
and backtester (`options_backtester.py`).

Covers all 5 exact reproductions from C:\\temp\\3rd_Party_Review.md (lines 59–70):
- #7a: Whole-response validation before destructive position sync
       (foreign account B row, null row, empty object / empty row dict, valid empty list for A)
- #7b: Order ownership/adoption, remaining-quantity tracking across partial fills,
       and non-terminal cancel responses (pending_cancel / cancel_requested / queued / confirmed)
- #7c: Recomputing executable premium, fees, EV, collateral, quantity & buying power
       from finite, matched, contemporaneous refreshed leg quotes immediately before dispatch
       (both single-leg $3,002 debit vs $2,500 BP AND multi-leg $0.60 natural credit vs $2.00)
- #7d: Exact contract identity & fresh, finite, uncrossed quote validation on exits
       (Nov 1 mismatched contract quote on Dec 2, stale same-contract quote, reordered lists)
- #7e: Spread backtester leg cashflow conservation ($0.01 sell / $0.04 buy -> -$0.03 debit
       rejected, NEVER booked as +$0.05 credit; sum(modeled_leg_cashflows) == reported_entry_cashflow)

Strictly isolated via `tmp_path` and mocks/fakes — NEVER touches live `database/*.db`.
"""

from __future__ import annotations

import math
import sqlite3
import sys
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
from Options_Trading_Campaign.options_backtester import OptionsBacktester
from Options_Trading_Campaign.rh_options_bridge import (
    BridgeConnectionError,
    OptionOrderPayload,
    OptionQuote,
    RobinhoodOptionsBridge,
)


# =============================================================================
# Shared Helpers
# =============================================================================

def _make_live_bridge(account_number: str = "ACCT-A") -> RobinhoodOptionsBridge:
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


def _seed_local_holdings(db_path: Path) -> None:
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
            INSERT INTO options_positions VALUES (
                'live-inst-1', 'SOFI', 'momentum_call', 'call', 10.0, '2026-12-18',
                'buy', 2, 1.00, 1.25, 50.0, 25.0, 200.0, 1.42, 1.15, 1.38,
                '2026-12-01T15:00:00+00:00', '2026-12-01T15:30:00+00:00', 0.45
            )
            """
        )
        conn.execute(
            """
            INSERT INTO options_positions VALUES (
                'live-inst-2', 'PLTR', 'wheel_csp', 'put', 20.0, '2026-12-18',
                'sell', 1, 0.80, 0.65, 15.0, 18.75, 2000.0, 0.80, 1.04, 0.50,
                '2026-12-01T15:00:00+00:00', '2026-12-01T15:30:00+00:00', -0.25
            )
            """
        )
        conn.commit()


def _read_local_holdings(db_path: Path):
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT instrument_id, high_watermark FROM options_positions ORDER BY instrument_id"
        ).fetchall()


def _make_option_quote(
    contract_id: str,
    bid: float,
    ask: float,
    mark: float | None = None,
    *,
    ts_iso: str,
    quote_source: str = "live_broker",
    is_synthetic: bool = False,
    delta: float = -0.30,
) -> OptionQuote:
    eff_mark = mark if mark is not None else round((bid + ask) / 2.0, 4)
    return OptionQuote(
        contract_id=contract_id,
        bid=bid,
        bid_size=25,
        ask=ask,
        ask_size=25,
        mark=eff_mark,
        volume=300,
        open_interest=1200,
        implied_volatility=0.50,
        delta=delta,
        gamma=0.05,
        theta=-0.02,
        vega=0.04,
        rho=-0.01,
        updated_at=ts_iso,
        quote_source=quote_source,
        is_synthetic=is_synthetic,
        observed_at=ts_iso,
    )


def _rpc_wrap(data):
    return {"result": {"structuredContent": {"data": data}}}


# =============================================================================
# Finding #7a — Whole-Response Validation Before Destructive Position Sync
# =============================================================================

class TestFinding7aWholeResponseSnapshotValidation:
    def test_foreign_account_row_only_marks_incomplete_and_preserves_local_holdings(self, tmp_path, monkeypatch):
        test_db = tmp_path / "sync_foreign.db"
        _seed_local_holdings(test_db)
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "ACCT-A")

        bridge = _make_live_bridge("ACCT-A")
        # Broker returns ONLY a row belonging to foreign account ACCT-B
        foreign_resp = _rpc_wrap({
            "positions": [
                {
                    "account_number": "ACCT-B",
                    "option_id": "opt-foreign-1",
                    "chain_symbol": "SOFI",
                    "quantity": "3",
                }
            ]
        })
        bridge._send_raw_jsonrpc = MagicMock(return_value=foreign_resp)

        snap = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap["complete"] is False
        assert snap["authoritative"] is False
        assert snap["cross_account_mismatch"] is True
        assert snap["reason"] == "foreign_account_row"
        assert snap["positions"] == []

        # get_positions() in live mode must also raise instead of returning []
        bridge._send_raw_jsonrpc = MagicMock(return_value=foreign_resp)
        with pytest.raises(BridgeConnectionError):
            bridge.get_positions("ACCT-A", nonzero=True)

        # Also test Robinhood account URL variant ("account": "https://.../accounts/ACCT-B/")
        url_foreign_resp = _rpc_wrap({
            "results": [
                {
                    "account": "https://api.robinhood.com/accounts/ACCT-B/",
                    "option_id": "opt-foreign-url",
                    "chain_symbol": "HOOD",
                    "quantity": "1",
                }
            ]
        })
        bridge._send_raw_jsonrpc = MagicMock(return_value=url_foreign_resp)
        snap_url = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap_url["complete"] is False
        assert snap_url["authoritative"] is False
        assert snap_url["cross_account_mismatch"] is True
        assert snap_url["reason"] == "foreign_account_row"

        # Destructive sync MUST refuse and preserve BOTH seeded holdings + HWMs
        ok = options_live_runner.sync_options_positions_to_db(
            snap["positions"], snapshot_meta=snap, expected_account="ACCT-A"
        )
        assert ok is False
        assert _read_local_holdings(test_db) == [("live-inst-1", 1.42), ("live-inst-2", 0.8)]

    def test_null_row_in_positions_marks_incomplete_and_preserves_local_holdings(self, tmp_path, monkeypatch):
        test_db = tmp_path / "sync_null_row.db"
        _seed_local_holdings(test_db)
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))

        bridge = _make_live_bridge("ACCT-A")
        bridge._send_raw_jsonrpc = MagicMock(return_value=_rpc_wrap({"positions": [None]}))

        snap = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap["complete"] is False
        assert snap["authoritative"] is False
        assert snap["reason"] == "malformed_position_row"
        assert snap["positions"] == []

        ok = options_live_runner.sync_options_positions_to_db(
            snap["positions"], snapshot_meta=snap, expected_account="ACCT-A"
        )
        assert ok is False
        assert _read_local_holdings(test_db) == [("live-inst-1", 1.42), ("live-inst-2", 0.8)]

        # Mixed valid row + null row must STILL fail whole-response validation
        bridge._send_raw_jsonrpc = MagicMock(
            return_value=_rpc_wrap({
                "positions": [
                    {"account_number": "ACCT-A", "option_id": "opt-1", "chain_symbol": "SOFI", "quantity": "1"},
                    None,
                ]
            })
        )
        snap_mixed = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap_mixed["complete"] is False
        assert snap_mixed["authoritative"] is False
        assert snap_mixed["reason"] == "malformed_position_row"

    def test_empty_object_and_empty_row_dict_preserve_local_holdings(self, tmp_path, monkeypatch):
        test_db = tmp_path / "sync_empty_obj.db"
        _seed_local_holdings(test_db)
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))

        bridge = _make_live_bridge("ACCT-A")

        # 1. Top-level empty object {} (missing 'positions'/'results')
        bridge._send_raw_jsonrpc = MagicMock(return_value=_rpc_wrap({}))
        snap_empty_obj = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap_empty_obj["complete"] is False
        assert snap_empty_obj["authoritative"] is False
        assert options_live_runner.sync_options_positions_to_db(
            snap_empty_obj["positions"], snapshot_meta=snap_empty_obj, expected_account="ACCT-A"
        ) is False

        # 2. List containing an empty dict [{}] (reproduces silent drop via quantity<=0!)
        bridge._send_raw_jsonrpc = MagicMock(return_value=_rpc_wrap({"positions": [{}]}))
        snap_empty_row = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap_empty_row["complete"] is False
        assert snap_empty_row["authoritative"] is False
        assert snap_empty_row["reason"] == "malformed_position_row"
        assert options_live_runner.sync_options_positions_to_db(
            snap_empty_row["positions"], snapshot_meta=snap_empty_row, expected_account="ACCT-A"
        ) is False

        # 3. Explicit null list {"positions": None}
        bridge._send_raw_jsonrpc = MagicMock(return_value=_rpc_wrap({"positions": None}))
        snap_null_list = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap_null_list["complete"] is False
        assert snap_null_list["authoritative"] is False
        assert options_live_runner.sync_options_positions_to_db(
            snap_null_list["positions"], snapshot_meta=snap_null_list, expected_account="ACCT-A"
        ) is False

        # 4. Malformed non-finite quantity row
        bridge._send_raw_jsonrpc = MagicMock(
            return_value=_rpc_wrap({"positions": [{"option_id": "opt-bad", "quantity": "NaN"}]})
        )
        snap_nan = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap_nan["complete"] is False
        assert snap_nan["authoritative"] is False
        assert snap_nan["reason"] == "malformed_position_row"

        # Seeded holdings untouched after all 4 malformed payloads
        assert _read_local_holdings(test_db) == [("live-inst-1", 1.42), ("live-inst-2", 0.8)]

    def test_valid_complete_empty_positions_list_for_account_a_cleanly_reconciles(self, tmp_path, monkeypatch):
        test_db = tmp_path / "sync_valid_empty.db"
        _seed_local_holdings(test_db)
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))

        bridge = _make_live_bridge("ACCT-A")
        bridge._send_raw_jsonrpc = MagicMock(return_value=_rpc_wrap({"positions": []}))

        snap = bridge.get_positions_snapshot("ACCT-A", nonzero=True)
        assert snap["complete"] is True
        assert snap["authoritative"] is True
        assert snap["source"] == "live_broker"
        assert snap["cross_account_mismatch"] is False
        assert snap["account_number"] == "ACCT-A"
        assert snap["positions"] == []

        # Tampered cross_account_mismatch flag must still block deletion in sync_options_positions_to_db
        tampered = dict(snap, cross_account_mismatch=True)
        assert options_live_runner.sync_options_positions_to_db(
            [], snapshot_meta=tampered, expected_account="ACCT-A"
        ) is False
        assert len(_read_local_holdings(test_db)) == 2

        # Wrong expected account must still block deletion
        assert options_live_runner.sync_options_positions_to_db(
            [], snapshot_meta=snap, expected_account="ACCT-B"
        ) is False
        assert len(_read_local_holdings(test_db)) == 2

        # Genuine authoritative, complete, account-A empty snapshot cleanly reconciles to 0 rows
        ok = options_live_runner.sync_options_positions_to_db(
            snap["positions"], snapshot_meta=snap, expected_account="ACCT-A"
        )
        assert ok is True
        assert _read_local_holdings(test_db) == []

    def test_e2e_cycle_preserves_local_holdings_on_foreign_null_and_empty_obj_responses(self, tmp_path, monkeypatch):
        for label, payload in [
            ("foreign_b", {"positions": [{"account_number": "ACCT-B", "option_id": "opt-b", "chain_symbol": "SOFI", "quantity": "2"}]}),
            ("null_row", {"positions": [None]}),
            ("empty_obj", {}),
            ("empty_row_dict", {"positions": [{}]}),
        ]:
            test_db = tmp_path / f"e2e_{label}.db"
            _seed_local_holdings(test_db)
            monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
            monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "ACCT-A")

            bridge = _make_live_bridge("ACCT-A")
            bridge._send_raw_jsonrpc = MagicMock(return_value=_rpc_wrap(payload))
            bridge.get_portfolio = MagicMock(return_value={"total_value": 5000.0, "equity_value": 2000.0, "cash": 2500.0, "buying_power": 2500.0})
            bridge.get_orders = MagicMock(return_value=[])
            bridge.place_order = MagicMock()
            bridge.close = MagicMock()

            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
                 patch("options_live_runner.is_regular_market_hours", return_value=True):
                options_live_runner.run_options_cycle()

            bridge.place_order.assert_not_called()
            assert _read_local_holdings(test_db) == [("live-inst-1", 1.42), ("live-inst-2", 0.8)], (
                f"Local holdings were erased for malformed snapshot case '{label}'!"
            )


# =============================================================================
# Finding #7b — Ownership/Adoption, Remaining Qty & Non-Terminal pending_cancel
# =============================================================================

class TestFinding7bOrderOwnershipAndPendingCancel:
    def _make_cycle_bridge(self, now_iso: str, resting_orders: list, cancel_return: dict):
        bridge = MagicMock()
        bridge.is_live = True
        bridge.active_mode = "live"
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": 5000.0,
            "equity_value": 2000.0,
            "cash": 2500.0,
            "buying_power": 2500.0,
        }
        bridge.get_positions_snapshot.return_value = {
            "positions": [],
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": now_iso,
            "generation": 1,
            "cross_account_mismatch": False,
        }
        bridge.get_orders.return_value = resting_orders
        bridge.cancel_order.return_value = cancel_return
        bridge.get_equity_positions.return_value = []
        bridge.get_equity_quote.return_value = {
            "symbol": "HOOD",
            "last_trade_price": "20.00",
            "bid_price": "19.99",
            "ask_price": "20.01",
            "updated_at": now_iso,
            "observed_at": now_iso,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        bridge.get_quotes.return_value = [
            _make_option_quote("hood-new-call", bid=0.98, ask=1.00, mark=0.99, ts_iso=now_iso, delta=0.35)
        ]
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": "ord-unexpected", "state": "confirmed"}
        return bridge

    def _make_hood_candidate(self) -> dict:
        future_exp = (date.today() + timedelta(days=20)).isoformat()
        return {
            "symbol": "HOOD",
            "strategy_name": "momentum_call",
            "option_type": "call",
            "direction": "debit",
            "contract_id": "hood-new-call",
            "legs": [{"option_id": "hood-new-call", "side": "buy", "position_effect": "open", "ratio_quantity": 1}],
            "strike": 21.0,
            "expiration_date": future_exp,
            "pop": 0.78,
            "expected_value": 25.0,
            "collateral_required": 100.0,
            "net_premium": 1.00,
            "bid": 0.98,
            "ask": 1.00,
            "mark": 0.99,
            "delta": 0.35,
            "iv": 0.50,
            "catalyst_score": 0.90,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }

    def test_external_partially_filled_hood_close_aged_21m_never_canceled_and_blocks_new_entry(self, tmp_path, monkeypatch):
        test_db = tmp_path / "ext_order.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "YOUR_RH_ACCOUNT_ID")
        monkeypatch.setattr(options_live_runner, "ADOPTED_ORDER_IDS", set())

        now_utc = datetime.now(timezone.utc)
        now_iso = now_utc.isoformat()
        created_21m_ago = (now_utc - timedelta(minutes=21)).isoformat()

        external_hood_close = {
            "id": "ext-hood-close-21m",
            "ref_id": "external-manual-ref-1",
            "chain_symbol": "HOOD",
            "state": "partially_filled",
            "quantity": "3",
            "processed_quantity": "1",
            "price": "1.20",
            "created_at": created_21m_ago,
            "legs": [{"option_id": "hood-existing-1", "side": "buy", "position_effect": "close", "ratio_quantity": 1}],
        }

        # Direct unit check of reconcile_resting_orders
        bridge_unit = MagicMock()
        rec = options_live_runner.reconcile_resting_orders(
            all_orders=[external_hood_close],
            bridge=bridge_unit,
            account_number="YOUR_RH_ACCOUNT_ID",
            db_path=str(test_db),
            now_utc=now_utc,
        )
        bridge_unit.cancel_order.assert_not_called()
        assert rec["skipped_external_order_ids"] == ["ext-hood-close-21m"]
        assert len(rec["open_orders"]) == 1
        assert rec["open_orders"][0]["processed_quantity"] == pytest.approx(1.0)
        assert rec["open_orders"][0]["remaining_quantity"] == pytest.approx(2.0)
        assert rec["open_orders"][0]["ownership"] == "external"
        assert "HOOD" in rec["open_order_symbols"]
        assert "HOOD" in rec["blocked_symbols"]

        # Full run_options_cycle(): MUST NOT cancel external order AND MUST NOT enter another HOOD order!
        bridge = self._make_cycle_bridge(
            now_iso=now_iso,
            resting_orders=[external_hood_close],
            cancel_return={"id": "ext-hood-close-21m", "state": "pending_cancel"},
        )
        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = [self._make_hood_candidate()]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        bridge.cancel_order.assert_not_called()
        bridge.place_order.assert_not_called()

    @pytest.mark.parametrize("non_terminal_state", ["pending_cancel", "cancel_requested", "queued", "confirmed"])
    def test_owned_or_adopted_order_non_terminal_cancel_blocks_new_hood_entry(self, tmp_path, monkeypatch, non_terminal_state):
        test_db = tmp_path / f"owned_cancel_{non_terminal_state}.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "YOUR_RH_ACCOUNT_ID")
        monkeypatch.setattr(options_live_runner, "ADOPTED_ORDER_IDS", set())

        # Record order in runner DB so it IS runner-owned
        options_live_runner.record_option_trade({
            "order_id": "runner-hood-1",
            "broker_order_id": "runner-hood-1",
            "ref_id": "runner-ref-1",
            "instrument_id": "hood-existing-1",
            "symbol": "HOOD",
            "strategy": "momentum_call",
            "option_type": "call",
            "strike": 20.0,
            "expiration_date": "2026-12-18",
            "side": "buy",
            "position_effect": "open",
            "quantity": 2,
            "remaining_quantity": 2,
            "limit_price": 1.00,
            "fill_price": None,
            "direction": "debit",
            "status": "confirmed",
            "created_at": "2026-12-02T14:00:00+00:00",
        }, db_path=str(test_db))

        now_utc = datetime.now(timezone.utc)
        now_iso = now_utc.isoformat()
        created_21m_ago = (now_utc - timedelta(minutes=21)).isoformat()

        owned_stale_order = {
            "id": "runner-hood-1",
            "ref_id": "runner-ref-1",
            "chain_symbol": "HOOD",
            "state": "partially_filled",
            "quantity": "2",
            "processed_quantity": "1",
            "price": "1.00",
            "created_at": created_21m_ago,
            "legs": [{"option_id": "hood-existing-1", "side": "buy", "position_effect": "open", "ratio_quantity": 1}],
        }

        bridge = self._make_cycle_bridge(
            now_iso=now_iso,
            resting_orders=[owned_stale_order],
            cancel_return={"id": "runner-hood-1", "state": non_terminal_state},
        )
        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = [self._make_hood_candidate()]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        # Cancel was attempted because it is runner-owned and >20m old
        bridge.cancel_order.assert_called_once_with("runner-hood-1", "YOUR_RH_ACCOUNT_ID")
        # Non-terminal cancel reply MUST keep HOOD blocked -> 0 new placements!
        bridge.place_order.assert_not_called()

    def test_explicit_adoption_and_terminal_cancel_behavior(self, tmp_path, monkeypatch):
        test_db = tmp_path / "adopted_and_terminal.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ADOPTED_ORDER_IDS", set())

        now_utc = datetime.now(timezone.utc)
        created_25m_ago = (now_utc - timedelta(minutes=25)).isoformat()

        adopted_order = {
            "id": "adopted-hood-99",
            "chain_symbol": "HOOD",
            "state": "confirmed",
            "quantity": "2",
            "processed_quantity": "0",
            "price": "1.00",
            "created_at": created_25m_ago,
        }

        # 1. Without adoption -> NOT canceled, stays in open_order_symbols
        b1 = MagicMock()
        r1 = options_live_runner.reconcile_resting_orders(
            [adopted_order], b1, account_number="YOUR_RH_ACCOUNT_ID", db_path=str(test_db), now_utc=now_utc
        )
        b1.cancel_order.assert_not_called()
        assert "HOOD" in r1["open_order_symbols"]

        # 2. Explicitly adopted + non-terminal pending_cancel -> canceled requested, STILL in open_orders/open_order_symbols
        b2 = MagicMock()
        b2.cancel_order.return_value = {"id": "adopted-hood-99", "state": "pending_cancel"}
        r2 = options_live_runner.reconcile_resting_orders(
            [adopted_order], b2, account_number="YOUR_RH_ACCOUNT_ID", db_path=str(test_db),
            adopted_order_ids={"adopted-hood-99"}, now_utc=now_utc,
        )
        b2.cancel_order.assert_called_once_with("adopted-hood-99", "YOUR_RH_ACCOUNT_ID")
        assert r2["pending_cancel_order_ids"] == ["adopted-hood-99"]
        assert len(r2["open_orders"]) == 1
        assert "HOOD" in r2["open_order_symbols"]

        # 3. Explicitly adopted + confirmed terminal 'cancelled' (0 filled) -> cleared cleanly!
        b3 = MagicMock()
        b3.cancel_order.return_value = {"id": "adopted-hood-99", "state": "cancelled"}
        r3 = options_live_runner.reconcile_resting_orders(
            [adopted_order], b3, account_number="YOUR_RH_ACCOUNT_ID", db_path=str(test_db),
            adopted_order_ids={"adopted-hood-99"}, now_utc=now_utc,
        )
        b3.cancel_order.assert_called_once_with("adopted-hood-99", "YOUR_RH_ACCOUNT_ID")
        assert r3["canceled_order_ids"] == ["adopted-hood-99"]
        assert r3["open_orders"] == []
        assert "HOOD" not in r3["open_order_symbols"]

        # 4. Owned partially filled order confirmed terminal 'cancelled' -> remainder canceled,
        #    but symbol stays in blocked_symbols for this cycle because processed_quantity > 0!
        partial_adopted = dict(adopted_order, id="adopted-partial-1", state="partially_filled", quantity="3", processed_quantity="1")
        b4 = MagicMock()
        b4.cancel_order.return_value = {"id": "adopted-partial-1", "state": "cancelled"}
        r4 = options_live_runner.reconcile_resting_orders(
            [partial_adopted], b4, account_number="YOUR_RH_ACCOUNT_ID", db_path=str(test_db),
            adopted_order_ids={"adopted-partial-1"}, now_utc=now_utc,
        )
        assert r4["canceled_order_ids"] == ["adopted-partial-1"]
        assert "HOOD" in r4["partially_filled_symbols"]
        assert "HOOD" in r4["blocked_symbols"]


# =============================================================================
# Finding #7c — Refreshed Contemporaneous Quote Economics Before Dispatch
# =============================================================================

class TestFinding7cRefreshedQuoteEconomicsBeforeDispatch:
    def test_single_leg_debit_refreshed_to_3002_with_2500_bp_rejected_zero_placements(self, tmp_path, monkeypatch):
        test_db = tmp_path / "refresh_3002.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "YOUR_RH_ACCOUNT_ID")

        now_iso = datetime.now(timezone.utc).isoformat()
        future_exp = (date.today() + timedelta(days=20)).isoformat()

        # Review exact counterexample:
        # Candidate carried $100 estimated requirement, +$25 EV, 78% POP.
        # Refresh returns $30.00 / $30.02 ($3,002 debit) while available buying power is $2,500!
        cand = {
            "symbol": "HOOD",
            "strategy_name": "momentum_call",
            "option_type": "call",
            "direction": "debit",
            "contract_id": "hood-call-jump",
            "legs": [{"option_id": "hood-call-jump", "side": "buy", "position_effect": "open", "ratio_quantity": 1}],
            "strike": 25.0,
            "expiration_date": future_exp,
            "pop": 0.78,
            "expected_value": 25.0,
            "collateral_required": 100.0,
            "net_premium": 1.00,
            "bid": 0.98,
            "ask": 1.00,
            "mark": 0.99,
            "delta": 0.45,
            "iv": 0.55,
            "catalyst_score": 0.90,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        jumped_quote = _make_option_quote("hood-call-jump", bid=30.00, ask=30.02, mark=30.01, ts_iso=now_iso, delta=0.95)

        # Direct builder check with $2,500 buying power -> raises ValueError
        with pytest.raises(ValueError, match="buying power"):
            options_live_runner.build_option_order_from_candidate(
                cand,
                equity_shares=0.0,
                account_number="YOUR_RH_ACCOUNT_ID",
                leg_quotes={"hood-call-jump": jumped_quote},
                available_buying_power=2500.0,
            )

        # Direct builder check without BP cap still recomputes exact $3,002+ debit and deeply negative EV
        built = options_live_runner.build_option_order_from_candidate(
            cand,
            equity_shares=0.0,
            account_number="YOUR_RH_ACCOUNT_ID",
            leg_quotes={"hood-call-jump": jumped_quote},
        )
        assert built["exec_price"] == pytest.approx(30.02)
        assert built["required_debit"] == pytest.approx(3002.03)
        assert built["collateral_required"] == pytest.approx(3002.03)
        assert built["expected_value"] < 0.0

        # End-to-end default route run_options_cycle(): MUST REJECT with 0 broker placement calls!
        bridge = MagicMock()
        bridge.is_live = True
        bridge.active_mode = "live"
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": 5000.0,
            "equity_value": 2500.0,
            "cash": 2500.0,
            "buying_power": 2500.0,
        }
        bridge.get_positions_snapshot.return_value = {
            "positions": [],
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": now_iso,
            "generation": 1,
            "cross_account_mismatch": False,
        }
        bridge.get_orders.return_value = []
        bridge.get_equity_positions.return_value = []
        bridge.get_equity_quote.return_value = {
            "symbol": "HOOD",
            "last_trade_price": "55.00",
            "bid_price": "54.99",
            "ask_price": "55.01",
            "updated_at": now_iso,
            "observed_at": now_iso,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        bridge.get_quotes.return_value = [jumped_quote]
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": "ord-must-not-happen", "state": "filled"}

        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = [cand]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        bridge.review_order.assert_not_called()
        bridge.place_order.assert_not_called()

    def test_multi_leg_credit_spread_computes_natural_060_not_200_and_blocks_negative_ev(self, tmp_path, monkeypatch):
        test_db = tmp_path / "spread_060.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "YOUR_RH_ACCOUNT_ID")

        now_iso = datetime.now(timezone.utc).isoformat()
        future_exp = (date.today() + timedelta(days=25)).isoformat()

        # Review exact counterexample:
        # Short leg bid=$2.00/ask=$2.05, Long leg bid=$1.35/ask=$1.40 -> natural credit = $2.00 - $1.40 = $0.60!
        # Candidate's top-level bid=$2.00 MUST NEVER be booked as a $2.00 credit!
        spread_cand = {
            "symbol": "SOFI",
            "strategy_name": "bull_put_credit",
            "option_type": "put",
            "direction": "credit",
            "strike": 20.0,
            "secondary_strike": 15.0,
            "expiration_date": future_exp,
            "pop": 0.78,
            "expected_value": 25.0,
            "collateral_required": 300.0,
            "net_premium": 2.00,
            "bid": 2.00,
            "ask": 2.05,
            "mark": 2.025,
            "delta": -0.30,
            "iv": 0.45,
            "catalyst_score": 0.90,
            "quote_source": "live_broker",
            "is_synthetic": False,
            "legs": [
                {"option_id": "put-short-20", "side": "sell", "position_effect": "open", "ratio_quantity": 1, "strike": 20.0},
                {"option_id": "put-long-15", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "strike": 15.0},
            ],
        }
        q_short = _make_option_quote("put-short-20", bid=2.00, ask=2.05, mark=2.025, ts_iso=now_iso, delta=-0.40)
        q_long = _make_option_quote("put-long-15", bid=1.35, ask=1.40, mark=1.375, ts_iso=now_iso, delta=-0.20)

        built = options_live_runner.build_option_order_from_candidate(
            spread_cand,
            equity_shares=0.0,
            account_number="YOUR_RH_ACCOUNT_ID",
            leg_quotes={"put-short-20": q_short, "put-long-15": q_long},
        )
        assert built["natural_credit"] == pytest.approx(0.60)
        assert built["limit_price"] == pytest.approx(0.60)
        assert built["payload"].price == pytest.approx(0.60)
        assert built["fees"] == pytest.approx(0.06)
        assert built["max_profit"] == pytest.approx(59.94)
        assert built["max_loss"] == pytest.approx(440.06)
        assert built["collateral_required"] == pytest.approx(440.06)
        assert built["expected_value"] < 0.0  # Recomputed EV is deeply negative!

        # End-to-end dispatch MUST reject the negative-EV spread with 0 broker calls
        bridge = MagicMock()
        bridge.is_live = True
        bridge.active_mode = "live"
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": 5000.0,
            "equity_value": 2000.0,
            "cash": 2500.0,
            "buying_power": 2500.0,
        }
        bridge.get_positions_snapshot.return_value = {
            "positions": [],
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": now_iso,
            "generation": 1,
            "cross_account_mismatch": False,
        }
        bridge.get_orders.return_value = []
        bridge.get_equity_positions.return_value = []
        bridge.get_equity_quote.return_value = {
            "symbol": "SOFI",
            "last_trade_price": "22.00",
            "bid_price": "21.99",
            "ask_price": "22.01",
            "updated_at": now_iso,
            "observed_at": now_iso,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        bridge.get_quotes.return_value = [q_long, q_short]  # Reordered intentionally!
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": "ord-bad-spread", "state": "filled"}

        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = [spread_cand]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        bridge.review_order.assert_not_called()
        bridge.place_order.assert_not_called()

    def test_multi_leg_credit_spread_positive_control_and_invalid_leg_rejections(self, tmp_path, monkeypatch):
        test_db = tmp_path / "spread_pos_ctrl.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "YOUR_RH_ACCOUNT_ID")

        now_utc = datetime.now(timezone.utc)
        now_iso = now_utc.isoformat()
        future_exp = (date.today() + timedelta(days=25)).isoformat()

        good_spread = {
            "symbol": "SOFI",
            "strategy_name": "bull_put_credit",
            "option_type": "put",
            "direction": "credit",
            "strike": 10.0,
            "secondary_strike": 9.0,
            "expiration_date": future_exp,
            "pop": 0.80,
            "expected_value": 10.0,
            "collateral_required": 70.0,
            "net_premium": 0.30,
            "min_credit": 0.25,
            "bid": 0.40,
            "ask": 0.42,
            "mark": 0.41,
            "delta": -0.25,
            "iv": 0.45,
            "catalyst_score": 0.90,
            "quote_source": "live_broker",
            "is_synthetic": False,
            "legs": [
                {"option_id": "put-s-10", "side": "sell", "position_effect": "open", "ratio_quantity": 1, "strike": 10.0},
                {"option_id": "put-l-9", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "strike": 9.0},
            ],
        }
        q_s = _make_option_quote("put-s-10", bid=0.40, ask=0.42, mark=0.41, ts_iso=now_iso)
        q_l = _make_option_quote("put-l-9", bid=0.09, ask=0.10, mark=0.095, ts_iso=now_iso)

        # Non-contemporaneous legs (90s apart) must be rejected at provenance gate!
        skew_bridge = MagicMock(is_live=True, active_mode="live")
        skew_bridge.get_equity_quote.return_value = {
            "symbol": "SOFI", "last_trade_price": "11.00", "quote_source": "live_broker", "is_synthetic": False, "observed_at": now_iso,
        }
        q_l_skewed = _make_option_quote("put-l-9", bid=0.09, ask=0.10, ts_iso=(now_utc - timedelta(seconds=90)).isoformat())
        skew_bridge.get_quotes.return_value = [q_s, q_l_skewed]
        ok_skew, reason_skew, _ = options_live_runner.validate_live_candidate_for_execution(good_spread, skew_bridge, now_utc=now_utc)
        assert not ok_skew
        assert "non_contemporaneous" in reason_skew

        # Non-finite quote (NaN) must be rejected!
        q_nan = _make_option_quote("put-s-10", bid=float("nan"), ask=0.42, ts_iso=now_iso)
        skew_bridge.get_quotes.return_value = [q_nan, q_l]
        ok_nan, reason_nan, _ = options_live_runner.validate_live_candidate_for_execution(good_spread, skew_bridge, now_utc=now_utc)
        assert not ok_nan
        assert "non_finite" in reason_nan

        # Missing leg 2 quote in builder MUST raise ValueError (never book short leg bid alone!)
        with pytest.raises(ValueError, match="Missing refreshed quote"):
            options_live_runner.build_option_order_from_candidate(good_spread, leg_quotes={"put-s-10": q_s})

        # Positive control: valid contemporaneous legs -> dispatches with natural_credit = $0.30!
        bridge = MagicMock()
        bridge.is_live = True
        bridge.active_mode = "live"
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": 5000.0,
            "equity_value": 2000.0,
            "cash": 2500.0,
            "buying_power": 2500.0,
        }
        bridge.get_positions_snapshot.return_value = {
            "positions": [],
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": now_iso,
            "generation": 1,
            "cross_account_mismatch": False,
        }
        bridge.get_orders.return_value = []
        bridge.get_equity_positions.return_value = []
        bridge.get_equity_quote.return_value = {
            "symbol": "SOFI",
            "last_trade_price": "11.00",
            "bid_price": "10.99",
            "ask_price": "11.01",
            "updated_at": now_iso,
            "observed_at": now_iso,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        bridge.get_quotes.return_value = [q_l, q_s]  # Reordered intentionally
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": "ord-good-spread", "state": "confirmed"}

        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = [good_spread]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        bridge.place_order.assert_called_once()
        placed_payload = bridge.place_order.call_args[0][0]
        assert isinstance(placed_payload, options_live_runner.OptionOrderPayload)
        assert placed_payload.price == pytest.approx(0.30)
        assert placed_payload.direction == "credit"
        assert len(placed_payload.legs) == 2

    def test_single_leg_debit_affordable_positive_control_dispatches_at_refreshed_ask(self, tmp_path, monkeypatch):
        test_db = tmp_path / "debit_pos_ctrl.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "YOUR_RH_ACCOUNT_ID")

        now_iso = datetime.now(timezone.utc).isoformat()
        future_exp = (date.today() + timedelta(days=20)).isoformat()

        cand = {
            "symbol": "HOOD",
            "strategy_name": "momentum_call",
            "option_type": "call",
            "direction": "debit",
            "contract_id": "hood-call-ok",
            "legs": [{"option_id": "hood-call-ok", "side": "buy", "position_effect": "open", "ratio_quantity": 1}],
            "strike": 21.0,
            "expiration_date": future_exp,
            "pop": 0.78,
            "expected_value": 25.0,
            "collateral_required": 100.0,
            "net_premium": 1.00,
            "bid": 0.98,
            "ask": 1.00,
            "mark": 0.99,
            "delta": 0.40,
            "iv": 0.50,
            "catalyst_score": 0.90,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        refreshed_q = _make_option_quote("hood-call-ok", bid=1.02, ask=1.04, mark=1.03, ts_iso=now_iso, delta=0.42)

        bridge = MagicMock()
        bridge.is_live = True
        bridge.active_mode = "live"
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": 5000.0,
            "equity_value": 2500.0,
            "cash": 2500.0,
            "buying_power": 2500.0,
        }
        bridge.get_positions_snapshot.return_value = {
            "positions": [],
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": now_iso,
            "generation": 1,
            "cross_account_mismatch": False,
        }
        bridge.get_orders.return_value = []
        bridge.get_equity_positions.return_value = []
        bridge.get_equity_quote.return_value = {
            "symbol": "HOOD",
            "last_trade_price": "20.50",
            "bid_price": "20.49",
            "ask_price": "20.51",
            "updated_at": now_iso,
            "observed_at": now_iso,
            "quote_source": "live_broker",
            "is_synthetic": False,
        }
        bridge.get_quotes.return_value = [refreshed_q]
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": "ord-debit-ok", "state": "confirmed"}

        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = [cand]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        bridge.place_order.assert_called_once()
        placed = bridge.place_order.call_args[0][0]
        assert isinstance(placed, options_live_runner.OptionOrderPayload)
        assert placed.price == pytest.approx(1.04)  # Recomputed at refreshed ask $1.04!
        assert placed.direction == "debit"
        with sqlite3.connect(test_db) as conn:
            row = conn.execute("SELECT limit_price, collateral_locked FROM options_trades WHERE order_id = 'ord-debit-ok'").fetchone()
        assert row is not None
        assert row[0] == pytest.approx(1.04)
        assert row[1] == pytest.approx(104.03)  # $104.00 + $0.03 fee!


# =============================================================================
# Finding #7d — Exact Contract Identity & Fresh Uncrossed Quote Validation on Exits
# =============================================================================

class TestFinding7dExitQuoteIdentityAndFreshness:
    def _run_exit_cycle(self, tmp_path, monkeypatch, held_position: dict, returned_quotes: list, now_utc: datetime):
        test_db = tmp_path / "exit_test.db"
        monkeypatch.setattr(options_live_runner, "DB_PATH", str(test_db))
        monkeypatch.setattr(options_live_runner, "ACCOUNT_NUMBER", "YOUR_RH_ACCOUNT_ID")
        now_iso = now_utc.isoformat()

        bridge = MagicMock()
        bridge.is_live = True
        bridge.active_mode = "live"
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": 5000.0,
            "equity_value": 1500.0,
            "cash": 2500.0,
            "buying_power": 2500.0,
        }
        bridge.get_positions_snapshot.return_value = {
            "positions": [held_position],
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": now_iso,
            "generation": 1,
            "cross_account_mismatch": False,
        }
        bridge.get_orders.return_value = []
        bridge.get_equity_positions.return_value = []
        bridge.get_quotes.return_value = returned_quotes
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": "ord-close-1", "state": "filled"}

        mock_scanner = MagicMock()
        mock_scanner.scan_live_radar.return_value = []

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.LiveRadarScanner", return_value=mock_scanner), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.OSINTRadar"), \
             patch("options_live_runner.datetime") as mock_dt:
            mock_dt.now.side_effect = lambda tz=None: now_utc.astimezone(tz) if tz else now_utc
            mock_dt.fromisoformat = datetime.fromisoformat
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
            options_live_runner.run_options_cycle()

        return bridge, test_db

    def test_nov1_different_contract_quote_never_triggers_dec2_buy_to_close(self, tmp_path, monkeypatch):
        # Exact review counterexample:
        # Held short contract on December 2, broker returns a November 1 quote for a DIFFERENT contract
        # priced at bid=$1.40 / ask=$1.45 -> MUST NOT trigger a $1.45 buy-to-close!
        dec2_utc = datetime(2026, 12, 2, 16, 0, 0, tzinfo=timezone.utc)
        nov1_iso = "2026-11-01T15:00:00+00:00"

        held_short = {
            "option_id": "held-short-put-dec",
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_open_price": 1.00,
            "type": "short",
            "option_type": "put",
            "strike_price": 9.0,
            "expiration_date": "2026-12-18",
        }
        unrelated_nov1_quote = _make_option_quote(
            contract_id="different-contract-nov1",
            bid=1.40,
            ask=1.45,
            mark=1.425,
            ts_iso=nov1_iso,
        )

        # Direct validator check
        ok, reason, _ = options_live_runner.select_and_validate_exit_quote(
            "held-short-put-dec", [unrelated_nov1_quote], now_utc=dec2_utc
        )
        assert not ok
        assert "contract_id_mismatch" in reason

        # Full cycle check -> 0 close orders placed!
        bridge, _ = self._run_exit_cycle(tmp_path, monkeypatch, held_short, [unrelated_nov1_quote], dec2_utc)
        bridge.place_order.assert_not_called()

    def test_stale_same_contract_and_fresh_wrong_contract_both_blocked(self, tmp_path, monkeypatch):
        dec2_utc = datetime(2026, 12, 2, 16, 0, 0, tzinfo=timezone.utc)
        nov1_iso = "2026-11-01T15:00:00+00:00"
        dec2_iso = dec2_utc.isoformat()

        held_short = {
            "option_id": "held-short-put-dec",
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_open_price": 1.00,
            "type": "short",
            "option_type": "put",
            "strike_price": 9.0,
            "expiration_date": "2026-12-18",
        }

        # 1. Same contract ID, but stale Nov 1 timestamp -> blocked!
        stale_same = _make_option_quote("held-short-put-dec", bid=1.40, ask=1.45, mark=1.425, ts_iso=nov1_iso)
        ok_stale, r_stale, _ = options_live_runner.select_and_validate_exit_quote("held-short-put-dec", [stale_same], now_utc=dec2_utc)
        assert not ok_stale
        assert "stale_exit_quote_age" in r_stale
        b1, _ = self._run_exit_cycle(tmp_path / "case1", monkeypatch, held_short, [stale_same], dec2_utc)
        b1.place_order.assert_not_called()

        # 2. Fresh Dec 2 timestamp, but wrong contract ID -> blocked!
        fresh_wrong = _make_option_quote("other-contract-xyz", bid=1.40, ask=1.45, mark=1.425, ts_iso=dec2_iso)
        b2, _ = self._run_exit_cycle(tmp_path / "case2", monkeypatch, held_short, [fresh_wrong], dec2_utc)
        b2.place_order.assert_not_called()

    def test_reordered_multi_contract_quote_lists_match_exact_contract_id(self, tmp_path, monkeypatch):
        dec2_utc = datetime(2026, 12, 2, 16, 0, 0, tzinfo=timezone.utc)
        dec2_iso = dec2_utc.isoformat()

        held_short = {
            "option_id": "held-short-put-dec",
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_open_price": 1.00,
            "type": "short",
            "option_type": "put",
            "strike_price": 9.0,
            "expiration_date": "2026-12-18",
        }

        # Case A: Reordered list puts unrelated $1.45 stop-trigger quote at index 0,
        # and actual held contract at index 1 priced flat ($0.98/$1.02 -> HOLD).
        # Runner MUST match index 1 by contract ID and NOT place a close order!
        q_unrelated_stop = _make_option_quote("unrelated-contract-A", bid=1.40, ask=1.45, mark=1.425, ts_iso=dec2_iso)
        q_held_flat = _make_option_quote("held-short-put-dec", bid=0.98, ask=1.02, mark=1.00, ts_iso=dec2_iso)
        b_hold, _ = self._run_exit_cycle(tmp_path / "reord_hold", monkeypatch, held_short, [q_unrelated_stop, q_held_flat], dec2_utc)
        b_hold.place_order.assert_not_called()

        # Case B: Reordered list puts unrelated flat quote at index 0,
        # and actual held contract at index 1 priced at $1.40/$1.45 (hard stop!).
        # Runner MUST match index 1 by contract ID and place $1.45 buy-to-close!
        q_unrelated_flat = _make_option_quote("unrelated-contract-B", bid=0.98, ask=1.02, mark=1.00, ts_iso=dec2_iso)
        q_held_stop = _make_option_quote("held-short-put-dec", bid=1.40, ask=1.45, mark=1.425, ts_iso=dec2_iso)
        b_exit, _ = self._run_exit_cycle(tmp_path / "reord_exit", monkeypatch, held_short, [q_unrelated_flat, q_held_stop], dec2_utc)
        b_exit.place_order.assert_called_once()
        placed = b_exit.place_order.call_args[0][0]
        assert placed["price"] == "1.45"
        assert placed["direction"] == "debit"
        assert placed["legs"][0]["option_id"] == "held-short-put-dec"
        assert placed["legs"][0]["side"] == "buy"
        assert placed["legs"][0]["position_effect"] == "close"

        # Case C: Long option exit with reordered quote list (matches held long contract at index 1, sell-to-close @ bid $0.65)
        held_long = {
            "option_id": "held-long-call-dec",
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_open_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 12.0,
            "expiration_date": "2026-12-18",
        }
        q_other_long = _make_option_quote("other-long-call", bid=1.50, ask=1.55, mark=1.525, ts_iso=dec2_iso, delta=0.55)
        q_held_long_stop = _make_option_quote("held-long-call-dec", bid=0.65, ask=0.69, mark=0.67, ts_iso=dec2_iso, delta=0.20)
        b_long, _ = self._run_exit_cycle(tmp_path / "reord_long", monkeypatch, held_long, [q_other_long, q_held_long_stop], dec2_utc)
        b_long.place_order.assert_called_once()
        placed_long = b_long.place_order.call_args[0][0]
        assert placed_long["price"] == "0.65"
        assert placed_long["direction"] == "credit"
        assert placed_long["legs"][0]["option_id"] == "held-long-call-dec"
        assert placed_long["legs"][0]["side"] == "sell"
        assert placed_long["legs"][0]["position_effect"] == "close"

    def test_exit_rejects_crossed_nonfinite_synthetic_and_unverified_quotes(self):
        dec2_utc = datetime(2026, 12, 2, 16, 0, 0, tzinfo=timezone.utc)
        dec2_iso = dec2_utc.isoformat()

        bad_quotes = [
            ("crossed", _make_option_quote("cid-1", bid=1.50, ask=1.40, mark=1.45, ts_iso=dec2_iso)),
            ("nan_ask", _make_option_quote("cid-1", bid=1.40, ask=float("nan"), mark=1.42, ts_iso=dec2_iso)),
            ("inf_bid", _make_option_quote("cid-1", bid=float("inf"), ask=1.45, mark=1.42, ts_iso=dec2_iso)),
            ("zero_bid", _make_option_quote("cid-1", bid=0.0, ask=1.45, mark=0.72, ts_iso=dec2_iso)),
            ("synthetic", _make_option_quote("cid-1", bid=1.40, ask=1.45, ts_iso=dec2_iso, is_synthetic=True)),
            ("paper_source", _make_option_quote("cid-1", bid=1.40, ask=1.45, ts_iso=dec2_iso, quote_source="paper")),
            ("missing_ts", _make_option_quote("cid-1", bid=1.40, ask=1.45, ts_iso="")),
        ]
        for label, bad_q in bad_quotes:
            ok, reason, _ = options_live_runner.select_and_validate_exit_quote("cid-1", [bad_q], now_utc=dec2_utc)
            assert ok is False, f"Expected exit quote rejection for {label}, got ok=True"
            assert reason != "ok"

        # evaluate_option_position_exit itself must also never trigger on crossed/NaN quotes
        res_crossed = options_live_runner.evaluate_option_position_exit(
            side="short", avg_open=1.00, bid=1.50, ask=1.40, mark=1.45,
            prev_hwm=1.00, dte_days=15, exp_date="2026-12-18", now_et=dec2_utc,
        )
        assert res_crossed["quote_valid"] is False
        assert res_crossed["exit_reason"] is None


# =============================================================================
# Finding #7e — Spread Backtester Leg Cashflow Conservation
# =============================================================================

class TestFinding7eBacktesterSpreadCashflowConservation:
    def test_001_short_004_long_spread_debit_rejected_never_books_005_credit(self, tmp_path):
        # Exact review counterexample:
        # Modeled legs sell at $0.01 and buy at $0.04 -> -$0.03 debit.
        # Backtester MUST reject the unfillable credit and NEVER fabricate a $0.05 credit!
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=str(tmp_path), enable_friction=True)

        def _fake_fill(side, mark, spot, strike, dte):
            return (0.01, 0.03) if side == "sell" else (0.04, 0.03)

        with patch.object(bt, "compute_fill_price", side_effect=_fake_fill):
            entry = bt.compute_credit_spread_entry(
                option_type="put",
                spot=11.0,
                short_strike=10.5,
                long_strike=9.5,
                dte=25,
                contracts=1,
            )

        assert entry["accepted"] is False
        assert entry["reason"] == "unfillable_non_positive_credit"
        assert entry["net_credit"] == pytest.approx(-0.03)
        assert entry["net_credit"] != pytest.approx(0.05)
        # Conservation invariant holds on modeled leg cashflows: (+0.97) + (-4.03) == -3.06
        assert entry["short_leg_cashflow"] == pytest.approx(0.97)
        assert entry["long_leg_cashflow"] == pytest.approx(-4.03)
        assert sum(entry["modeled_leg_cashflows"]) == pytest.approx(entry["reported_entry_cashflow"])
        assert entry["reported_entry_cashflow"] == pytest.approx(-3.06)

        # Full allocation phase MUST reject the trade and leave cash, collateral & open_positions untouched!
        spots = {"SOFI": 9.5, "HOOD": 10.5, "PLTR": 11.5, "F": 11.0}
        with patch.object(bt, "compute_fill_price", side_effect=_fake_fill):
            bt._phase_strategy_allocation(spots, "2026-01-05", strategy_mode="spreads")

        assert bt.open_positions == []
        assert bt.cash == pytest.approx(1000.0)
        assert bt.risk_guard.cash_balance == pytest.approx(1000.0)
        assert bt.risk_guard.locked_cash == pytest.approx(0.0)

    def test_zero_credit_and_below_min_hurdle_spreads_rejected(self, tmp_path):
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=str(tmp_path), enable_friction=True)

        # Zero net credit ($0.02 - $0.02 = $0.00) -> rejected
        with patch.object(bt, "compute_fill_price", side_effect=[(0.02, 0.03), (0.02, 0.03)]):
            e_zero = bt.compute_credit_spread_entry("put", 11.0, 10.5, 9.5, dte=25)
        assert e_zero["accepted"] is False
        assert e_zero["reason"] == "unfillable_non_positive_credit"
        assert sum(e_zero["modeled_leg_cashflows"]) == pytest.approx(e_zero["reported_entry_cashflow"])

        # Below min_net_credit hurdle ($0.04 - $0.03 = $0.01 < $0.05) -> rejected
        with patch.object(bt, "compute_fill_price", side_effect=[(0.04, 0.03), (0.03, 0.03)]):
            e_hurdle = bt.compute_credit_spread_entry("put", 11.0, 10.5, 9.5, dte=25, min_net_credit=0.05)
        assert e_hurdle["accepted"] is False
        assert e_hurdle["reason"] == "below_min_credit_hurdle"
        assert sum(e_hurdle["modeled_leg_cashflows"]) == pytest.approx(e_hurdle["reported_entry_cashflow"])

    def test_valid_credit_spread_conserves_modeled_leg_cashflows_exactly(self, tmp_path):
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=str(tmp_path), enable_friction=True)

        def _good_fill(side, mark, spot, strike, dte):
            return (0.35, 0.03) if side == "sell" else (0.10, 0.03)

        spots = {"SOFI": 9.5, "HOOD": 10.5, "PLTR": 11.5, "F": 11.0}
        with patch.object(bt, "compute_fill_price", side_effect=_good_fill):
            bt._phase_strategy_allocation(spots, "2026-01-05", strategy_mode="spreads")

        assert len(bt.open_positions) == 1
        pos = bt.open_positions[0]
        assert pos.strategy == "bull_put_credit"
        assert pos.entry_price == pytest.approx(0.25)

        leg_cfs = pos.metadata["modeled_leg_cashflows"]
        reported_cf = pos.metadata["reported_entry_cashflow"]
        # Short leg: +$35.00 - $0.03 = +$34.97; Long leg: -$10.00 - $0.03 = -$10.03; Sum = +$24.94
        assert leg_cfs == [pytest.approx(34.97), pytest.approx(-10.03)]
        assert sum(leg_cfs) == pytest.approx(reported_cf)
        assert reported_cf == pytest.approx(24.94)
        assert bt.cash - 1000.0 == pytest.approx(reported_cf)
        assert bt.risk_guard.locked_cash == pytest.approx(100.0 - 24.94)


# =============================================================================
# Finding #18 — Behavioral Parity With vs Without PYTEST_CURRENT_TEST
# =============================================================================

class TestFinding18PytestEnvParity:
    def _run_probe_subprocess(self, probe_code: str, pytest_env_value: str | None) -> dict:
        import json
        import os
        import subprocess

        env = os.environ.copy()
        if pytest_env_value is None:
            env.pop("PYTEST_CURRENT_TEST", None)
        else:
            env["PYTEST_CURRENT_TEST"] = pytest_env_value

        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        assert lines, f"Subprocess produced no output. stderr={proc.stderr}"
        return json.loads(lines[-1])

    def test_options_live_runner_exit_widening_and_open_bell_cooldown_parity_in_fresh_subprocesses(self):
        probe_code = """
import json
from datetime import datetime, timezone, timedelta
import options_live_runner

est = timezone(timedelta(hours=-5))

# 1. Low-premium (<$0.75) stop-loss widening check:
#    avg_open=$0.35 -> (0.12 / 0.35) * 100 = 34.29% widened stop (capped at 35.0%) vs 30.0% base.
#    At bid=$0.24 (-31.43% loss), widened stop MUST hold; explicit opt-out triggers stop!
low_prem_default = options_live_runner.evaluate_option_position_exit(
    side="long",
    avg_open=0.35,
    bid=0.24,
    ask=0.25,
    mark=0.245,
    prev_hwm=0.35,
    dte_days=20,
    exp_date="2026-12-22",
    now_et=datetime(2026, 12, 2, 11, 0, tzinfo=est),
    calib_opt_tp=35.0,
    calib_opt_dip=12.0,
    calib_opt_sl=30.0,
)
low_prem_optout = options_live_runner.evaluate_option_position_exit(
    side="long",
    avg_open=0.35,
    bid=0.24,
    ask=0.25,
    mark=0.245,
    prev_hwm=0.35,
    dte_days=20,
    exp_date="2026-12-22",
    now_et=datetime(2026, 12, 2, 11, 0, tzinfo=est),
    calib_opt_tp=35.0,
    calib_opt_dip=12.0,
    calib_opt_sl=30.0,
    disable_low_premium_stop_widening=True,
)

# 2. 09:30-09:35 ET opening-bell cooldown with tight spread (<= 8%):
#    Default MUST enforce opening-bell cooldown identically whether PYTEST_CURRENT_TEST is set or unset!
#    Explicit disable_open_bell_hwm_cooldown=True allows triggering on tight spread.
open_bell_hwm_default = options_live_runner.evaluate_option_position_exit(
    side="long",
    avg_open=1.00,
    bid=1.03,
    ask=1.05,
    mark=1.04,
    prev_hwm=1.20,
    dte_days=15,
    exp_date="2026-12-18",
    now_et=datetime(2026, 12, 2, 9, 32, tzinfo=est),
    calib_opt_tp=35.0,
    calib_opt_dip=12.0,
    calib_opt_sl=30.0,
)
open_bell_hwm_optout = options_live_runner.evaluate_option_position_exit(
    side="long",
    avg_open=1.00,
    bid=1.03,
    ask=1.05,
    mark=1.04,
    prev_hwm=1.20,
    dte_days=15,
    exp_date="2026-12-18",
    now_et=datetime(2026, 12, 2, 9, 32, tzinfo=est),
    calib_opt_tp=35.0,
    calib_opt_dip=12.0,
    calib_opt_sl=30.0,
    disable_open_bell_hwm_cooldown=True,
)

print(json.dumps({
    "low_prem_default": low_prem_default,
    "low_prem_optout": low_prem_optout,
    "open_bell_hwm_default": open_bell_hwm_default,
    "open_bell_hwm_optout": open_bell_hwm_optout,
}, sort_keys=True))
"""
        res_unset = self._run_probe_subprocess(probe_code, pytest_env_value=None)
        res_set = self._run_probe_subprocess(probe_code, pytest_env_value="test_parity::case (call)")

        # Exact production-vs-pytest parity!
        assert res_unset == res_set

        # Verify actual production semantics are preserved in both environments
        assert res_unset["low_prem_default"]["eff_calib_opt_sl"] == pytest.approx(34.29)
        assert res_unset["low_prem_default"]["exit_reason"] is None
        assert res_unset["low_prem_optout"]["eff_calib_opt_sl"] == pytest.approx(30.0)
        assert res_unset["low_prem_optout"]["exit_reason"] is not None
        assert "Hard Stop" in res_unset["low_prem_optout"]["exit_reason"]

        assert res_unset["open_bell_hwm_default"]["is_opening_bell_cooldown"] is True
        assert res_unset["open_bell_hwm_default"]["exit_reason"] is None
        assert res_unset["open_bell_hwm_optout"]["is_opening_bell_cooldown"] is False
        assert res_unset["open_bell_hwm_optout"]["exit_reason"] is not None

    def test_weekend_regression_small_n_parity_with_and_without_pytest_env(self, tmp_path):
        db_path = tmp_path / "small_n_parity.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE campaign_regression_parameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    calibrated_at TEXT,
                    strategy_name TEXT,
                    min_catalyst_score REAL,
                    rapid_tp_pct REAL,
                    post_spike_dip_exit_pct REAL,
                    stop_loss_pct REAL,
                    win_rate REAL,
                    profit_factor REAL,
                    sharpe_ratio REAL,
                    sample_count INTEGER,
                    metadata_json TEXT
                )
                """
            )
            conn.execute(
                """
                INSERT INTO campaign_regression_parameters (
                    calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                    post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                    sharpe_ratio, sample_count, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "2026-12-01T12:00:00+00:00",
                    "level2_options_momentum",
                    0.82,
                    42.0,
                    14.0,
                    28.0,
                    0.75,
                    2.10,
                    1.80,
                    3,  # Small sample_count < 10
                    "{}",
                ),
            )
            conn.commit()

        probe_code = f"""
import json
from engine.weekend_historical_regression import load_calibrated_regression_parameters, DEFAULT_STRATEGY_OPTIONS

db = r"{str(db_path)}"
res_default = load_calibrated_regression_parameters(db_path=db, strategy_name=DEFAULT_STRATEGY_OPTIONS, allow_state_fallback=False)
res_explicit = load_calibrated_regression_parameters(db_path=db, strategy_name=DEFAULT_STRATEGY_OPTIONS, allow_state_fallback=False, allow_synthetic_small_n=True)
print(json.dumps({{"default": res_default, "explicit": res_explicit}}, sort_keys=True))
"""
        res_unset = self._run_probe_subprocess(probe_code, pytest_env_value=None)
        res_set = self._run_probe_subprocess(probe_code, pytest_env_value="test_parity::small_n (call)")

        # Identical behavior whether PYTEST_CURRENT_TEST is set or unset!
        assert res_unset == res_set
        assert res_unset["default"]["is_default"] is True
        assert res_unset["default"].get("rejected_negative_fit") is True
        assert res_unset["explicit"]["is_default"] is False
        assert res_unset["explicit"]["rapid_tp_pct"] == pytest.approx(42.0)
        assert res_unset["explicit"]["sample_count"] == 3

