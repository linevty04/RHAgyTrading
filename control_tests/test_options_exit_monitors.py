"""
test_options_exit_monitors.py - Comprehensive Unit and Integration Test Suite
for Autonomous Level 2 Cash-Backed Options Exit Monitors and Lifecycle Protection.

Milestone 2 (R2):
1. Dynamic profit targets (+30% for <= 7 DTE; +38% for > 7 DTE)
2. High-watermark progressive trailing ratchets (+15% HWM -> +4% floor; +25% HWM -> +12% floor; 12% dip exit)
3. Hard stop-loss (-30% with <= 35% spread guard)
4. 0-DTE expiration defense triggering at 3:00 PM ET ahead of 3:30 PM broker cutoff
5. Resting close-order deduplication and stale order cancellation (> 20 min)
6. Accurate realized PnL recording to options_trades in SQLite
7. Prevention of position deletion on transient quote failures
8. End-to-end integration and multi-position lifecycle management
"""

import os
import sys
import uuid
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import options_live_runner

_FUTURE_EXP_DATE = (datetime.now(timezone.utc).date() + timedelta(days=30)).isoformat()


# =============================================================================
# BASE TEST FIXTURE WITH ISOLATED DATABASE
# =============================================================================

class BaseOptionsExitTest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.test_db_path = os.path.join(self.tmp_dir.name, "test_trading_memory.db")
        self.orig_db_path = options_live_runner.DB_PATH
        options_live_runner.DB_PATH = self.test_db_path

    def tearDown(self):
        options_live_runner.DB_PATH = self.orig_db_path
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def _init_positions_table(self):
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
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
        """)
        conn.commit()
        conn.close()

    def _create_mock_bridge(self, open_positions, quotes=None, resting_orders=None, cash=500.0, equity=3000.0):
        bridge = MagicMock()
        bridge.is_live = True
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": equity,
            "cash": cash,
            "buying_power": cash
        }
        bridge.get_positions.return_value = open_positions
        bridge.get_positions_snapshot.return_value = {
            "positions": open_positions,
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 1,
        }
        bridge.get_orders.return_value = resting_orders or []
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": f"ord-exit-{uuid.uuid4().hex[:8]}", "state": "filled"}
        bridge.cancel_order.return_value = {"state": "cancelled"}
        stamped_quotes = list(quotes or [])
        if stamped_quotes and len(stamped_quotes) == len(open_positions):
            for pos_item, q_item in zip(open_positions, stamped_quotes):
                if q_item is None:
                    continue
                cid = pos_item.get("option_id") or pos_item.get("instrument_id")
                if isinstance(getattr(q_item, "contract_id", None), MagicMock) or getattr(q_item, "contract_id", None) in (None, ""):
                    q_item.contract_id = cid
                if isinstance(getattr(q_item, "quote_source", None), MagicMock) or getattr(q_item, "quote_source", None) in (None, ""):
                    q_item.quote_source = "live_broker"
                if isinstance(getattr(q_item, "is_synthetic", None), MagicMock) or getattr(q_item, "is_synthetic", None) is None:
                    q_item.is_synthetic = False
                if isinstance(getattr(q_item, "observed_at", None), MagicMock) or getattr(q_item, "observed_at", None) in (None, ""):
                    q_item.observed_at = None

        def _serve_stamped_quotes(_ids=None):
            now_val = options_live_runner.datetime.now(timezone.utc)
            now_iso = now_val.isoformat() if hasattr(now_val, "isoformat") else datetime.now(timezone.utc).isoformat()
            for q_item in stamped_quotes:
                if q_item is not None and getattr(q_item, "observed_at", None) is None:
                    q_item.observed_at = now_iso
            return stamped_quotes

        bridge.get_quotes.side_effect = _serve_stamped_quotes if stamped_quotes else None
        bridge.get_quotes.return_value = stamped_quotes
        return bridge


# =============================================================================
# 1. DYNAMIC PROFIT TARGETS (+30% / +38%)
# =============================================================================

class TestDynamicProfitTargets(BaseOptionsExitTest):
    """
    Verifies dynamic profit targets:
    - Short-dated options (<= 7 DTE): +30.0% gain target
    - Medium-dated options (> 7 DTE): +38.0% gain target
    - Boundary transitions at exact 7 DTE vs 8 DTE
    - Execution mark priorities and limit price calculations
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_short_dated_option_exits_at_30_pct_profit(self, mock_hours):
        """Short-dated option (<= 7 DTE) at +30.0% gain triggers take-profit exit."""
        pos_id = "pos-call-3dte"
        exp_date = (datetime.now(timezone(timedelta(hours=-4))) + timedelta(days=3)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": exp_date
        }]

        q = MagicMock()
        q.mark = 1.32
        q.bid = 1.30  # +30.0% gain
        q.ask = 1.34
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        self.assertEqual(call_args["price"], "1.30")
        self.assertEqual(call_args["direction"], "credit")
        self.assertEqual(call_args["legs"][0]["side"], "sell")
        self.assertEqual(call_args["legs"][0]["position_effect"], "close")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_short_dated_option_below_30_pct_does_not_exit(self, mock_hours):
        """Short-dated option at +29.0% gain (< +30%) does NOT trigger exit."""
        pos_id = "pos-call-sub30"
        exp_date = (datetime.now(timezone(timedelta(hours=-4))) + timedelta(days=3)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": exp_date
        }]

        q = MagicMock()
        q.mark = 1.30
        q.bid = 1.29  # +29.0% gain (sub-threshold)
        q.ask = 1.31
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_medium_dated_option_requires_38_pct_not_30_pct(self, mock_hours):
        """Medium-dated option (14 DTE > 7 DTE) at +30.0% gain does NOT exit (needs +38%)."""
        pos_id = "pos-call-14dte"
        exp_date = (datetime.now(timezone(timedelta(hours=-4))) + timedelta(days=14)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "CRWD",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 300.0,
            "expiration_date": exp_date
        }]

        q = MagicMock()
        q.mark = 2.62
        q.bid = 2.60  # +30.0% gain (< +38.0% target for 14 DTE)
        q.ask = 2.64
        q.delta = 0.50
        q.iv = 0.60

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_medium_dated_option_exits_at_38_pct_profit(self, mock_hours):
        """Medium-dated option (14 DTE) at +39.0% gain triggers take-profit exit."""
        pos_id = "pos-call-14dte-hit"
        exp_date = (datetime.now(timezone(timedelta(hours=-4))) + timedelta(days=14)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "CRWD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 300.0,
            "expiration_date": exp_date
        }]

        q = MagicMock()
        q.mark = 1.40
        q.bid = 1.39  # +39.0% gain (> +38.0% target for 14 DTE)
        q.ask = 1.42
        q.delta = 0.50
        q.iv = 0.60

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        self.assertEqual(call_args["price"], "1.39")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_exact_7_dte_corridor_boundary(self, mock_hours):
        """Contract at exactly 7 DTE has target_pct == 30.0% and exits at +31.0%."""
        import zoneinfo
        pos_id = "pos-call-exact-7dte"
        exp_date = (datetime.now(zoneinfo.ZoneInfo("America/New_York")) + timedelta(days=7)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": exp_date
        }]

        q = MagicMock()
        q.mark = 1.32
        q.bid = 1.31  # +31.0% (triggers <= 7 DTE target of 30%)
        q.ask = 1.34
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_exact_8_dte_corridor_boundary(self, mock_hours):
        """Contract at exactly 8 DTE has target_pct == 38.0% and does NOT exit at +31%."""
        import zoneinfo
        pos_id = "pos-call-exact-8dte"
        exp_date = (datetime.now(zoneinfo.ZoneInfo("America/New_York")) + timedelta(days=8)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": exp_date
        }]

        q = MagicMock()
        q.mark = 1.32
        q.bid = 1.31  # +31% gain (sub-threshold for 8 DTE which requires 38%)
        q.ask = 1.33
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_exec_mark_uses_bid_over_mark_when_available(self, mock_hours):
        """When bid is positive, limit price is anchored to bid, not mark."""
        pos_id = "pos-call-bid-exec"
        exp_date = (datetime.now(timezone(timedelta(hours=-4))) + timedelta(days=3)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": exp_date
        }]

        q = MagicMock()
        q.mark = 1.45
        q.bid = 1.35  # +35% gain on bid
        q.ask = 1.55
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        self.assertEqual(mock_bridge.place_order.call_args[0][0]["price"], "1.35")


# =============================================================================
# 2. HIGH-WATERMARK PROGRESSIVE TRAILING RATCHETS
# =============================================================================

class TestHighWatermarkProgressiveRatchets(BaseOptionsExitTest):
    """
    Verifies HWM ratchets:
    - Tier 1: HWM >= +15% -> stop floor max(cost * 1.04, hwm * 0.88)
    - Tier 2: HWM >= +25% -> stop floor max(cost * 1.12, hwm * 0.88)
    - 12% dip exit when price dips 12% from peak
    - Monotonicity: HWM never decreases
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hwm_tier_1_activation_at_15_pct_locks_4_pct_floor(self, mock_hours):
        """HWM reached +15% ($1.15 on $1.00 cost). Stop floor locked at $1.04. Price drops to $1.03 -> exits."""
        pos_id = "pos-hwm-tier1"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (instrument_id, symbol, strike, average_open_price, high_watermark)
            VALUES (?, 'APLD', 15.0, 1.00, 1.15)
        """, (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.04
        q.bid = 1.03  # Below $1.04 floor
        q.ask = 1.05
        q.delta = 0.40
        q.iv = 0.50

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        self.assertEqual(call_args["price"], "1.03")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hwm_tier_1_holds_position_above_4_pct_floor(self, mock_hours):
        """HWM at +15% ($1.15). Price at $1.08 is above $1.04 stop floor -> no exit."""
        pos_id = "pos-hwm-tier1-hold"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (instrument_id, symbol, strike, average_open_price, high_watermark)
            VALUES (?, 'APLD', 15.0, 1.00, 1.15)
        """, (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.09
        q.bid = 1.08  # Above $1.04 floor
        q.ask = 1.10
        q.delta = 0.40
        q.iv = 0.50

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hwm_tier_2_activation_at_25_pct_locks_12_pct_floor(self, mock_hours):
        """HWM reached +25% ($2.50 on $2.00 cost). Stop floor locked at $2.24 (+12%). Bid drops to $2.22 -> exits."""
        pos_id = "pos-hwm-tier2"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (instrument_id, symbol, strike, average_open_price, high_watermark)
            VALUES (?, 'NVDA', 140.0, 2.00, 2.50)
        """, (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "NVDA",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 140.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 2.23
        q.bid = 2.22  # Below max($2.00 * 1.12 = $2.24, $2.50 * 0.88 = $2.20)
        q.ask = 2.24
        q.delta = 0.55
        q.iv = 0.45

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        self.assertEqual(call_args["price"], "2.22")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hwm_tier_2_12_pct_dip_exit_triggers_on_peak_pullback(self, mock_hours):
        """HWM reached +40% ($1.40 on $1.00 cost). 12% dip floor is $1.40 * 0.88 = $1.232. Bid drops to $1.22 -> exits."""
        pos_id = "pos-hwm-12dip"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (instrument_id, symbol, strike, average_open_price, high_watermark)
            VALUES (?, 'PLTR', 45.0, 1.00, 1.40)
        """, (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "PLTR",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 45.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.23
        q.bid = 1.22  # Dropped > 12% from $1.40 peak
        q.ask = 1.24
        q.delta = 0.50
        q.iv = 0.50

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        self.assertEqual(call_args["price"], "1.22")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hwm_monotonicity_never_decreases(self, mock_hours):
        """HWM stored in SQLite never decreases when price pulls back."""
        pos_id = "pos-hwm-mono"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("INSERT INTO options_positions (instrument_id, symbol, strike, average_open_price, high_watermark) VALUES (?, 'SOFI', 10.0, 1.00, 1.30)", (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.15  # Mark drops to 1.15
        q.bid = 1.14
        q.ask = 1.16
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        hwm_stored = conn.execute("SELECT high_watermark FROM options_positions WHERE instrument_id = ?", (pos_id,)).fetchone()[0]
        conn.close()
        self.assertAlmostEqual(hwm_stored, 1.30, places=2)


# =============================================================================
# 3. HARD STOP-LOSS (-30% WITH <= 35% SPREAD GUARD)
# =============================================================================

class TestHardStopLossAndSpreadGuard(BaseOptionsExitTest):
    """
    Verifies hard stop-loss:
    - -30.0% drawdown limit on long option positions
    - Spread guard <= 35.0%: prevents dumping into illiquid/wide spreads
    - Rejection of order placement when spread > 35%
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hard_stop_loss_triggers_at_minus_30_pct(self, mock_hours):
        """Long call bought @ $2.00, bid drops to $1.38 (-31.0%), spread is 2.8% <= 35% -> triggers stop-loss."""
        pos_id = "pos-hard-stop"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "DIS",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 100.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.40
        q.bid = 1.38  # -31.0%
        q.ask = 1.42  # spread = 0.04 / 1.40 = 2.85% <= 35%
        q.delta = 0.35
        q.iv = 0.40

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        self.assertEqual(call_args["price"], "1.38")
        self.assertEqual(call_args["legs"][0]["side"], "sell")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hard_stop_suppressed_when_spread_exceeds_35_pct(self, mock_hours):
        """Bid drops to -35%, but spread is 37.5% (> 35%) -> stop-loss suppressed to prevent slippage disaster."""
        pos_id = "pos-spread-guard"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "DIS",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 100.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.60
        q.bid = 1.30  # -35.0%
        q.ask = 1.90  # spread = (1.90 - 1.30) / 1.60 = 37.5% > 35%
        q.delta = 0.35
        q.iv = 0.40

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hard_stop_allowed_at_clean_34_pct_spread(self, mock_hours):
        """Spread 34.0% <= 35.0% allows stop loss execution."""
        pos_id = "pos-spread-34"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "DIS",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 100.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        # mark = 1.00, bid = 0.83, ask = 1.17 -> spread = 0.34 / 1.00 = 34.0% <= 35%
        q = MagicMock()
        q.mark = 1.00
        q.bid = 0.83  # -58.5% loss on 2.00 cost
        q.ask = 1.17
        q.delta = 0.30
        q.iv = 0.40

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hard_stop_at_35_point_2_pct_spread_boundary(self, mock_hours):
        """Spread fraction 35.2% (> 35.0%) suppresses stop loss."""
        pos_id = "pos-spread-352"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "DIS",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 100.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.00
        q.bid = 0.824
        q.ask = 1.176  # spread = 0.352 / 1.00 = 35.2% > 35%
        q.delta = 0.30
        q.iv = 0.40

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hard_stop_sub_threshold_at_minus_29_pct_does_not_trigger(self, mock_hours):
        """Bid drops to -29.0% (> -30.0%) -> does NOT trigger stop loss."""
        pos_id = "pos-sub-stop"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "DIS",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 100.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock()
        q.mark = 1.43
        q.bid = 1.42  # -29.0%
        q.ask = 1.44
        q.delta = 0.35
        q.iv = 0.40

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()


# =============================================================================
# 4. 0-DTE EXPIRATION DEFENSE (3:00 PM ET AHEAD OF 3:30 PM BROKER CUTOFF)
# =============================================================================

class TestZeroDTEExpirationDefense(BaseOptionsExitTest):
    """
    Verifies 0-DTE expiration defense:
    - Triggers at 3:00 PM ET (15:00 EDT) ahead of Robinhood's 3:30 PM cutoff
    - Closes 0-DTE positions regardless of current PnL
    - Submits limit order with 5% aggressive discount to ensure immediate fill
    - Preserves $0.01 minimum price floor
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_defense_triggers_at_3_00_pm_et_regardless_of_pnl(self, mock_hours):
        """0-DTE contract at 3:00 PM EDT triggers defense exit even with small neutral PnL."""
        now_edt = datetime.now(timezone(timedelta(hours=-4))).replace(hour=15, minute=0, second=5)
        today_str = now_edt.strftime("%Y-%m-%d")

        pos_id = "pos-0dte-call"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": today_str
        }]

        q = MagicMock()
        q.mark = 0.99
        q.bid = 0.98
        q.ask = 1.00
        q.delta = 0.40
        q.iv = 0.50

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.datetime") as mock_dt, \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            mock_dt.now.return_value = now_edt
            mock_dt.fromisoformat = datetime.fromisoformat
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        # 5% discount on bid 0.98 -> round(0.98 * 0.95, 2) = 0.93
        self.assertEqual(call_args["price"], "0.93")
        self.assertEqual(call_args["legs"][0]["position_effect"], "close")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_defense_enforces_one_cent_floor(self, mock_hours):
        """0-DTE contract with mark/bid = $0.01 enforces $0.01 floor (does not drop to $0.00)."""
        now_edt = datetime.now(timezone(timedelta(hours=-4))).replace(hour=15, minute=10)
        today_str = now_edt.strftime("%Y-%m-%d")

        pos_id = "pos-0dte-penny"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 0.50,
            "type": "long",
            "option_type": "call",
            "strike_price": 12.0,
            "expiration_date": today_str
        }]

        q = MagicMock()
        q.mark = 0.01
        q.bid = 0.01
        q.ask = 0.02
        q.delta = 0.05
        q.iv = 0.90

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.datetime") as mock_dt, \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            mock_dt.now.return_value = now_edt
            mock_dt.fromisoformat = datetime.fromisoformat
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        call_args = mock_bridge.place_order.call_args[0][0]
        self.assertEqual(call_args["price"], "0.01")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_defense_does_not_trigger_before_3_00_pm_et(self, mock_hours):
        """0-DTE contract at 2:59 PM EDT (14:59) does NOT trigger expiration defense."""
        now_edt = datetime.now(timezone(timedelta(hours=-4))).replace(hour=14, minute=59, second=50)
        today_str = now_edt.strftime("%Y-%m-%d")

        pos_id = "pos-0dte-early"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": today_str
        }]

        q = MagicMock()
        q.mark = 1.00
        q.bid = 0.99
        q.ask = 1.01
        q.delta = 0.40
        q.iv = 0.50

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.datetime") as mock_dt, \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            mock_dt.now.return_value = now_edt
            mock_dt.fromisoformat = datetime.fromisoformat
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_non_0dte_does_not_trigger_expiration_defense_at_3_00_pm(self, mock_hours):
        """Option expiring next week does NOT trigger expiration defense at 3:00 PM EDT."""
        now_edt = datetime.now(timezone(timedelta(hours=-4))).replace(hour=15, minute=5)
        next_week_str = (now_edt + timedelta(days=7)).strftime("%Y-%m-%d")

        pos_id = "pos-7dte"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": next_week_str
        }]

        q = MagicMock()
        q.mark = 1.00
        q.bid = 0.99
        q.ask = 1.01
        q.delta = 0.40
        q.iv = 0.50

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.datetime") as mock_dt, \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            mock_dt.now.return_value = now_edt
            mock_dt.fromisoformat = datetime.fromisoformat
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_defense_active_throughout_window_until_3_30_pm(self, mock_hours):
        """0-DTE position at 15:20 EDT triggers defense exit ahead of 15:30 cutoff."""
        now_edt = datetime.now(timezone(timedelta(hours=-4))).replace(hour=15, minute=20)
        today_str = now_edt.strftime("%Y-%m-%d")

        pos_id = "pos-0dte-1520"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": today_str
        }]

        q = MagicMock()
        q.mark = 0.50
        q.bid = 0.48
        q.ask = 0.52
        q.delta = 0.20
        q.iv = 0.70

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.datetime") as mock_dt, \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            mock_dt.now.return_value = now_edt
            mock_dt.fromisoformat = datetime.fromisoformat
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)


# =============================================================================
# 5. RESTING CLOSE-ORDER DEDUPLICATION & STALE ORDER CANCELLATION
# =============================================================================

class TestRestingCloseOrderDeduplication(BaseOptionsExitTest):
    """
    Verifies resting close-order deduplication:
    - Skips duplicate close order when active resting close order exists
    - Allows exit order when resting order has position_effect == 'open'
    - Cancels stale resting close orders older than 20 minutes and reissues
    - Isolates deduplication by option_id (does not cross-suppress other contracts)
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_resting_close_order_prevents_duplicate_close_submission(self, mock_hours):
        """Active resting close order exists for target option -> exit submission skipped."""
        pos_id = "pos-dedup-target"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        resting_close = {
            "id": "ord-resting-close-1",
            "state": "confirmed",
            "price": "1.50",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "legs": [{
                "option_id": pos_id,
                "side": "sell",
                "position_effect": "close",
                "ratio_quantity": 1
            }]
        }

        q = MagicMock()
        q.mark = 1.50
        q.bid = 1.48  # +48% profit (take profit triggered)
        q.ask = 1.52
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q], resting_orders=[resting_close])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.review_order.assert_not_called()
        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_resting_open_order_does_not_block_close_exit(self, mock_hours):
        """Resting order has position_effect == 'open' -> does NOT block close exit."""
        pos_id = "pos-open-effect"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        resting_open = {
            "id": "ord-resting-open-1",
            "state": "confirmed",
            "price": "0.95",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "legs": [{
                "option_id": pos_id,
                "side": "buy",
                "position_effect": "open",
                "ratio_quantity": 1
            }]
        }

        q = MagicMock()
        q.mark = 1.45
        q.bid = 1.42  # +42% profit
        q.ask = 1.48
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q], resting_orders=[resting_open])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_stale_resting_close_order_cancelled_after_20_minutes(self, mock_hours):
        """Resting close order older than 20 minutes is cancelled and reissued."""
        pos_id = "pos-stale-close"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        stale_ts = (datetime.now(timezone.utc) - timedelta(minutes=25)).isoformat()
        stale_order = {
            "id": "ord-stale-close-99",
            "state": "confirmed",
            "quantity": "1",
            "price": "1.60",
            "created_at": stale_ts,
            "legs": [{
                "option_id": pos_id,
                "side": "sell",
                "position_effect": "close",
                "ratio_quantity": 1
            }]
        }

        q = MagicMock()
        q.mark = 1.45
        q.bid = 1.42
        q.ask = 1.48
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q], resting_orders=[stale_order])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle(adopted_order_ids=["ord-stale-close-99"])

        mock_bridge.cancel_order.assert_called_once_with("ord-stale-close-99", "YOUR_RH_ACCOUNT_ID")
        self.assertEqual(mock_bridge.place_order.call_count, 1)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_fresh_resting_close_order_under_20_minutes_not_cancelled(self, mock_hours):
        """Resting close order 5 minutes old is NOT cancelled and blocks duplicate submission."""
        pos_id = "pos-fresh-resting"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        fresh_ts = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        resting_close = {
            "id": "ord-fresh-close-5m",
            "state": "confirmed",
            "price": "1.50",
            "created_at": fresh_ts,
            "legs": [{
                "option_id": pos_id,
                "side": "sell",
                "position_effect": "close",
                "ratio_quantity": 1
            }]
        }

        q = MagicMock()
        q.mark = 1.45
        q.bid = 1.42
        q.ask = 1.48
        q.delta = 0.45
        q.iv = 0.55

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q], resting_orders=[resting_close])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.cancel_order.assert_not_called()
        mock_bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_resting_close_for_different_contract_does_not_block_target(self, mock_hours):
        """Resting close on contract A does NOT block exit execution for contract B."""
        posA = "pos-contract-A"
        posB = "pos-contract-B"
        open_pos = [
            {"option_id": posA, "chain_symbol": "SOFI", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": _FUTURE_EXP_DATE},
            {"option_id": posB, "chain_symbol": "PLTR", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": _FUTURE_EXP_DATE}
        ]

        resting_for_A = {
            "id": "ord-close-A",
            "state": "confirmed",
            "price": "1.50",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "legs": [{"option_id": posA, "side": "sell", "position_effect": "close", "ratio_quantity": 1}]
        }

        now_q_iso = datetime.now(timezone.utc).isoformat()
        qA = MagicMock(contract_id=posA, quote_source="live_broker", is_synthetic=False, observed_at=now_q_iso, mark=1.00, bid=0.99, ask=1.01, delta=0.40, iv=0.50)
        qB = MagicMock(contract_id=posB, quote_source="live_broker", is_synthetic=False, observed_at=now_q_iso, mark=1.45, bid=1.42, ask=1.48, delta=0.50, iv=0.55)  # +42% profit on B

        mock_bridge = self._create_mock_bridge(open_pos, resting_orders=[resting_for_A])
        mock_bridge.get_quotes.side_effect = [[qA], [qB]]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.place_order.call_count, 1)
        self.assertEqual(mock_bridge.place_order.call_args[0][0]["legs"][0]["option_id"], posB)


# =============================================================================
# 6. ACCURATE REALIZED PNL RECORDING TO options_trades
# =============================================================================

class TestRealizedPnLRecordingAndPersistence(BaseOptionsExitTest):
    """
    Verifies accurate realized PnL recording to options_trades in SQLite:
    - Long options: (exit_price - avg_open) * mult * qty
    - Short options: (avg_open - exit_price) * mult * qty
    - closed_at timestamp set only when filled
    - All 22 table columns properly populated
    """

    def test_long_call_closing_fill_calculates_positive_pnl(self):
        """Closing long call for profit records correct positive realized PnL."""
        fill = {"id": "ord-close-pnl-1", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-pnl-1",
            sym="SOFI",
            opt_type_val="call",
            strike_val=12.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=2,
            exit_price=1.60,
            avg_open=1.00,
            side="long",
            mult=100.0,
            db_path=self.test_db_path
        )

        self.assertAlmostEqual(rec["realized_pnl"], 120.0, places=2)
        self.assertEqual(rec["status"], "filled")
        self.assertIsNotNone(rec["closed_at"])

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT realized_pnl, closed_at FROM options_trades WHERE order_id = 'ord-close-pnl-1'").fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row[0], 120.0, places=2)
        self.assertIsNotNone(row[1])

    def test_long_put_closing_fill_calculates_negative_pnl(self):
        """Closing long put for stop-loss records accurate negative realized PnL."""
        fill = {"id": "ord-close-pnl-2", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-pnl-2",
            sym="DJT",
            opt_type_val="put",
            strike_val=7.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=0.65,
            avg_open=1.00,
            side="long",
            mult=100.0,
            db_path=self.test_db_path
        )

        self.assertAlmostEqual(rec["realized_pnl"], -35.0, places=2)

    def test_short_put_csp_closing_fill_calculates_positive_pnl(self):
        """Buy-to-close short put CSP at 85% profit harvest records accurate positive realized PnL."""
        fill = {"id": "ord-close-pnl-3", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-pnl-3",
            sym="SOFI",
            opt_type_val="put",
            strike_val=9.0,
            exp_date="2026-11-20",
            close_side="buy",
            close_dir="debit",
            qty=1,
            exit_price=0.10,
            avg_open=0.75,
            side="short",
            mult=100.0,
            db_path=self.test_db_path
        )

        self.assertAlmostEqual(rec["realized_pnl"], 65.0, places=2)

    def test_non_filled_order_records_zero_realized_pnl_and_null_closed_at(self):
        """Unfilled submitted order records realized_pnl = 0.0 and closed_at = None."""
        fill = {"id": "ord-unfilled", "state": "submitted"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-unfilled",
            sym="APLD",
            opt_type_val="call",
            strike_val=15.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=1.50,
            avg_open=1.00,
            side="long",
            mult=100.0,
            db_path=self.test_db_path
        )

        self.assertEqual(rec["realized_pnl"], 0.0)
        self.assertIsNone(rec["closed_at"])

    def test_filled_order_records_valid_iso_utc_timestamps(self):
        """Filled closing order records valid ISO-8601 UTC timestamps in created_at and closed_at."""
        fill = {"id": "ord-valid-ts", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-ts-1",
            sym="SOFI",
            opt_type_val="call",
            strike_val=10.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=1.50,
            avg_open=1.00,
            side="long",
            mult=100.0,
            db_path=self.test_db_path
        )

        c_dt = datetime.fromisoformat(rec["created_at"])
        cl_dt = datetime.fromisoformat(rec["closed_at"])
        self.assertIsNotNone(c_dt)
        self.assertIsNotNone(cl_dt)

    def test_all_22_columns_persisted_to_options_trades(self):
        """options_trades SQLite table contains all 22 required columns with accurate values."""
        fill = {"id": "ord-22-cols", "state": "filled", "ref_id": "ref-22-cols"}
        options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-22-cols",
            sym="NVDA",
            opt_type_val="put",
            strike_val=130.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=2.00,
            avg_open=1.50,
            side="long",
            delta=-0.45,
            iv=0.55,
            mult=100.0,
            db_path=self.test_db_path
        )

        conn = sqlite3.connect(self.test_db_path)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(options_trades)").fetchall()]
        expected_cols = [
            "order_id", "ref_id", "symbol", "strategy", "option_type", "strike",
            "expiration_date", "side", "position_effect", "quantity", "limit_price",
            "fill_price", "direction", "premium_total", "collateral_locked",
            "pop", "delta", "iv", "status", "created_at", "closed_at", "realized_pnl"
        ]
        conn.close()
        for col in expected_cols:
            self.assertIn(col, cols, f"Missing column {col} in options_trades")


# =============================================================================
# 7. PREVENTION OF POSITION DELETION ON TRANSIENT QUOTE FAILURES
# =============================================================================

class TestTransientQuoteFailureResilience(BaseOptionsExitTest):
    """
    Verifies resilience against quote API failures:
    - If get_quotes returns empty or fails, open positions MUST NOT be deleted from options_positions
    - Stored HWM, marks, and risk parameters are preserved
    - Positions are only removed from database when broker actually confirms position is closed
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_single_position_quote_failure_preserves_position_in_db(self, mock_hours):
        """Broker holds open position, but get_quotes returns empty -> position MUST NOT be deleted."""
        pos_id = "pos-quote-fail-1"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (instrument_id, symbol, strike, average_open_price, current_mark, high_watermark)
            VALUES (?, 'SOFI', 10.0, 1.00, 1.20, 1.25)
        """, (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT instrument_id, high_watermark FROM options_positions WHERE instrument_id = ?", (pos_id,)).fetchone()
        conn.close()

        self.assertIsNotNone(row, "Position must NOT be deleted from options_positions on transient quote failure")
        self.assertAlmostEqual(row[1], 1.25, places=2, msg="HWM must be preserved across quote failure")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_multi_position_partial_quote_failure_preserves_unquoted_position(self, mock_hours):
        """Two positions held. Position 1 quote succeeds, Position 2 quote missing -> Position 2 MUST NOT be deleted."""
        pos1 = "pos-multi-1"
        pos2 = "pos-multi-2"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("INSERT INTO options_positions (instrument_id, symbol, average_open_price, high_watermark) VALUES (?, 'SOFI', 1.00, 1.10)", (pos1,))
        conn.execute("INSERT INTO options_positions (instrument_id, symbol, average_open_price, high_watermark) VALUES (?, 'PLTR', 2.00, 2.30)", (pos2,))
        conn.commit()
        conn.close()

        open_pos = [
            {"option_id": pos1, "chain_symbol": "SOFI", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": _FUTURE_EXP_DATE},
            {"option_id": pos2, "chain_symbol": "PLTR", "quantity": 1, "average_price": 2.00, "type": "long", "expiration_date": _FUTURE_EXP_DATE}
        ]

        q1 = MagicMock(mark=1.05, bid=1.04, ask=1.06, delta=0.40, iv=0.50)

        mock_bridge = self._create_mock_bridge(open_pos)
        mock_bridge.get_quotes.side_effect = [[q1], []]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        count = conn.execute("SELECT COUNT(*) FROM options_positions").fetchone()[0]
        pos2_row = conn.execute("SELECT instrument_id, high_watermark FROM options_positions WHERE instrument_id = ?", (pos2,)).fetchone()
        conn.close()

        self.assertEqual(count, 2, "Both positions must remain in options_positions")
        self.assertIsNotNone(pos2_row)
        self.assertAlmostEqual(pos2_row[1], 2.30, places=2)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_quote_api_exception_does_not_crash_cycle_or_wipe_positions(self, mock_hours):
        """get_quotes raising Exception is caught gracefully without wiping DB."""
        pos_id = "pos-exc-test"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("INSERT INTO options_positions (instrument_id, symbol, average_open_price, high_watermark) VALUES (?, 'SOFI', 1.00, 1.25)", (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{"option_id": pos_id, "chain_symbol": "SOFI", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": _FUTURE_EXP_DATE}]
        mock_bridge = self._create_mock_bridge(open_pos)
        mock_bridge.get_quotes.side_effect = Exception("Broker 503 Service Unavailable / Rate Limit")

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT instrument_id FROM options_positions WHERE instrument_id = ?", (pos_id,)).fetchone()
        conn.close()
        self.assertIsNotNone(row, "Position must be preserved even if get_quotes raises Exception")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_broker_confirmed_closed_position_is_removed_cleanly(self, mock_hours):
        """When broker confirms position is truly closed (open_positions is empty), table is cleanly emptied."""
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("INSERT INTO options_positions (instrument_id, symbol) VALUES ('pos-closed', 'SOFI')")
        conn.commit()
        conn.close()

        mock_bridge = self._create_mock_bridge(open_positions=[])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        count = conn.execute("SELECT COUNT(*) FROM options_positions").fetchone()[0]
        conn.close()
        self.assertEqual(count, 0, "Position must be deleted when broker actually confirms 0 open positions")


# =============================================================================
# 8. OPTIONS EXIT MONITORS END-TO-END INTEGRATION
# =============================================================================

class TestOptionsExitMonitorsIntegration(BaseOptionsExitTest):
    """
    End-to-end integration scenarios verifying concurrent multi-position evaluation,
    off-hours suppression, and lifecycle state persistence.
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=False)
    def test_off_hours_skips_exit_order_submission_preserves_db_marks(self, mock_hours):
        """Outside market hours: updates DB marks, but NEVER submits exit orders."""
        pos_id = "pos-offhours"
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": _FUTURE_EXP_DATE
        }]

        q = MagicMock(mark=1.45, bid=1.42, ask=1.48, delta=0.45, iv=0.55)

        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        mock_bridge.place_order.assert_not_called()

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT instrument_id, current_mark, high_watermark FROM options_positions WHERE instrument_id = ?", (pos_id,)).fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertAlmostEqual(row[1], 1.45, places=2)
        self.assertAlmostEqual(row[2], 1.45, places=2)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_e2e_cycle_with_multi_position_heterogeneous_exits(self, mock_hours):
        """Multi-position cycle evaluating 0-DTE defense, take-profit, hard stop, and dedup simultaneously."""
        now_edt = datetime.now(timezone(timedelta(hours=-4))).replace(hour=15, minute=5)
        today_str = now_edt.strftime("%Y-%m-%d")
        future_str = (now_edt + timedelta(days=14)).strftime("%Y-%m-%d")

        pos_0dte = "pos-e2e-0dte"
        pos_tp = "pos-e2e-tp"
        pos_stop = "pos-e2e-stop"
        pos_dedup = "pos-e2e-dedup"

        open_pos = [
            {"option_id": pos_0dte, "chain_symbol": "SOFI", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": today_str},
            {"option_id": pos_tp, "chain_symbol": "PLTR", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": future_str},
            {"option_id": pos_stop, "chain_symbol": "DIS", "quantity": 1, "average_price": 2.00, "type": "long", "expiration_date": future_str},
            {"option_id": pos_dedup, "chain_symbol": "APLD", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": future_str},
        ]

        resting_for_dedup = {
            "id": "ord-dedup-active",
            "state": "confirmed",
            "price": "1.50",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "legs": [{"option_id": pos_dedup, "side": "sell", "position_effect": "close", "ratio_quantity": 1}]
        }

        q_ts = now_edt.astimezone(timezone.utc).isoformat()
        q_0dte = MagicMock(contract_id=pos_0dte, quote_source="live_broker", is_synthetic=False, observed_at=q_ts, mark=1.00, bid=0.98, ask=1.02, delta=0.40, iv=0.50)
        q_tp = MagicMock(contract_id=pos_tp, quote_source="live_broker", is_synthetic=False, observed_at=q_ts, mark=1.45, bid=1.45, ask=1.47, delta=0.50, iv=0.55)
        q_stop = MagicMock(contract_id=pos_stop, quote_source="live_broker", is_synthetic=False, observed_at=q_ts, mark=1.30, bid=1.30, ask=1.34, delta=0.30, iv=0.45)
        q_dedup = MagicMock(contract_id=pos_dedup, quote_source="live_broker", is_synthetic=False, observed_at=q_ts, mark=1.40, bid=1.40, ask=1.42, delta=0.45, iv=0.50)

        mock_bridge = self._create_mock_bridge(open_pos, resting_orders=[resting_for_dedup])
        mock_bridge.get_quotes.side_effect = [[q_0dte], [q_tp], [q_stop], [q_dedup]]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.datetime") as mock_dt, \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            mock_dt.now.return_value = now_edt
            mock_dt.fromisoformat = datetime.fromisoformat
            options_live_runner.run_options_cycle()

        # Exactly 3 exit orders submitted (0dte, tp, stop); pos_dedup was skipped
        self.assertEqual(mock_bridge.place_order.call_count, 3)
        placed_option_ids = [c[0][0]["legs"][0]["option_id"] for c in mock_bridge.place_order.call_args_list]
        self.assertIn(pos_0dte, placed_option_ids)
        self.assertIn(pos_tp, placed_option_ids)
        self.assertIn(pos_stop, placed_option_ids)
        self.assertNotIn(pos_dedup, placed_option_ids)


class TestFrontierOptionsAndControllerEnhancements(BaseOptionsExitTest):
    """Verifies the 6 Frontier Enhancements and hardened Level 2 Option Entry/Exit Lifecycle."""

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_tick_increment_005_fallback_on_close_review(self, mock_hours):
        """When broker review rejects a $0.01-increment limit price for a $0.05-tick series,
        options_live_runner automatically snaps to the $0.05 grid and succeeds."""
        pos_id = "pos-tick-snap"
        exp_date = (datetime.now(timezone(timedelta(hours=-4))) + timedelta(days=3)).strftime("%Y-%m-%d")
        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "NFLX",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "put",
            "strike_price": 63.0,
            "expiration_date": exp_date
        }]
        q = MagicMock(mark=1.34, bid=1.33, ask=1.35, delta=-0.32, iv=0.42)
        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])
        mock_bridge.review_order.side_effect = [
            {"order_checks": {"tick_size": "Order price must be in $0.05 increments"}},
            {"order_checks": {}}
        ]
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        self.assertEqual(mock_bridge.review_order.call_count, 2)
        self.assertEqual(mock_bridge.place_order.call_count, 1)
        self.assertEqual(mock_bridge.place_order.call_args[0][0]["price"], "1.30")

    def test_controller_hawkes_decay_and_all_universe_catalyst_bridge(self):
        """Verifies continuous-time Hawkes catalyst decay (>2h), multi-source cluster boost,
        and All-Universe Catalyst Bridge in Controller."""
        from pathlib import Path
        from trading_control.service import Controller
        root = Path(self.tmp_dir.name)
        (root / "database").mkdir(parents=True, exist_ok=True)
        (root / "state").mkdir(parents=True, exist_ok=True)
        disc_db = root / "database/discovery.db"
        with sqlite3.connect(disc_db) as conn:
            conn.execute(
                "CREATE TABLE catalysts (symbol TEXT, observed_at TEXT, expires_at TEXT, direction REAL, score REAL, kind TEXT, payload TEXT)"
            )
            conn.execute(
                "CREATE TABLE equity_research (symbol TEXT PRIMARY KEY, momentum_5 REAL, momentum_20 REAL, realized_volatility REAL, updated_at TEXT, tradable INTEGER)"
            )
            now_dt = datetime.now(timezone.utc)
            # Fresh catalyst (<= 2h) has weight 1.0
            conn.execute(
                "INSERT INTO catalysts VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("FRESH1", now_dt.isoformat(), (now_dt + timedelta(hours=12)).isoformat(), 1.0, 0.80, "headline_breakout", "{}")
            )
            # Aged catalyst (8h old -> 6h past 2h window -> 1 half-life = 0.5x)
            conn.execute(
                "INSERT INTO catalysts VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("AGED1", (now_dt - timedelta(hours=8)).isoformat(), (now_dt + timedelta(hours=12)).isoformat(), 1.0, 0.80, "headline_breakout", "{}")
            )
            conn.execute(
                "INSERT INTO equity_research VALUES ('FRESH1', 0.04, 0.11, 0.32, ?, 1)",
                (now_dt.isoformat(),)
            )
            conn.commit()

        ctrl = Controller.__new__(Controller)
        ctrl.root = root
        ctrl.config = {"symbols": ["SOFI", "PLTR"]}
        s_fresh, _ = ctrl.catalyst_score("FRESH1")
        s_aged, _ = ctrl.catalyst_score("AGED1")
        self.assertAlmostEqual(s_fresh, 0.80, places=3)
        self.assertLess(s_aged, 0.45)
        self.assertGreater(s_aged, 0.35)

        bridged = ctrl._enrich_all_universe_catalyst_features({}, 0.65)
        self.assertIn("FRESH1", bridged)
        self.assertEqual(bridged["FRESH1"]["source"], "all_universe_catalyst_bridge")


if __name__ == "__main__":
    unittest.main()
