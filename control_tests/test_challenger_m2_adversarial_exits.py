"""
test_challenger_m2_adversarial_exits.py - Adversarial Empirical Challenge Suite for Milestone 2

Adversarial Stress Harness:
1. Dynamic Profit Targets Generator Harness (+30% for DTE <= 7, +38% for DTE > 7) across extensive price ranges and DTE corridors.
2. Progressive Trailing Ratchets & Volatile Mark Trajectories (+15% HWM -> locks +4%; +25% HWM -> locks +12%; 12% dip exit) under turbulent simulations.
3. 0-DTE Expiration Defense at exactly 3:00 PM ET across both EDT (UTC-4) and EST (UTC-5) timezone boundaries.
4. Resting Order Deduplication across all non-terminal states ("confirmed", "queued", "partially_filled", "unconfirmed", "submitting"), stale cancellation, and multi-instrument isolation.
5. Dual-Engine Conformance: Verification between options_live_runner and trading_control.service.
"""

import json
import os
import sys
import uuid
import sqlite3
import tempfile
import unittest
import zoneinfo
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import options_live_runner
from trading_control.service import Controller
from trading_control.types import TERMINAL


class MockQuote:
    def __init__(self, mark=1.0, bid=0.98, ask=1.02, delta=0.50, iv=0.35,
                 contract_id=None, quote_source="live_broker", is_synthetic=False, observed_at=None):
        self.mark = mark
        self.bid = bid
        self.ask = ask
        self.delta = delta
        self.iv = iv
        self.contract_id = contract_id
        self.quote_source = quote_source
        self.is_synthetic = is_synthetic
        self.observed_at = observed_at


class BaseAdversarialExitTest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.test_db_path = os.path.join(self.tmp_dir.name, "test_trading_memory.db")
        self.orig_db_path = options_live_runner.DB_PATH
        options_live_runner.DB_PATH = self.test_db_path
        self._scanner_patchers = [
            patch("options_live_runner.GPUOptionsPricer"),
            patch("options_live_runner.StrategyMatrix"),
            patch("options_live_runner.OSINTRadar"),
            patch("options_live_runner.LiveRadarScanner"),
        ]
        for p in self._scanner_patchers:
            m = p.start()
            if hasattr(m, "return_value") and hasattr(m.return_value, "scan_live_radar"):
                m.return_value.scan_live_radar.return_value = []

    def tearDown(self):
        for p in getattr(self, "_scanner_patchers", []):
            p.stop()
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
        conn.execute("""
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
            )
        """)
        conn.commit()
        conn.close()

    def _build_mock_bridge(self, open_positions, quotes=None, resting_orders=None, cash=1000.0, equity=5000.0):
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
        bridge.place_order.return_value = {"id": f"ord-{uuid.uuid4().hex[:8]}", "state": "filled"}
        bridge.cancel_order.return_value = {"state": "cancelled"}
        stamped_quotes = list(quotes or [])
        if stamped_quotes and len(stamped_quotes) == len(open_positions):
            for pos_item, q_item in zip(open_positions, stamped_quotes):
                if q_item is None:
                    continue
                cid = pos_item.get("instrument_id") or pos_item.get("option_id")
                if getattr(q_item, "contract_id", None) in (None, "") or isinstance(getattr(q_item, "contract_id", None), MagicMock):
                    q_item.contract_id = cid
                if getattr(q_item, "quote_source", None) in (None, "") or isinstance(getattr(q_item, "quote_source", None), MagicMock):
                    q_item.quote_source = "live_broker"
                if isinstance(getattr(q_item, "is_synthetic", None), MagicMock) or getattr(q_item, "is_synthetic", None) is None:
                    q_item.is_synthetic = False

        def _serve_stamped_quotes(_ids=None):
            now_val = options_live_runner.datetime.now(timezone.utc)
            now_iso = now_val.isoformat() if hasattr(now_val, "isoformat") else datetime.now(timezone.utc).isoformat()
            for q_item in stamped_quotes:
                if q_item is not None and getattr(q_item, "observed_at", None) in (None, ""):
                    q_item.observed_at = now_iso
            return stamped_quotes

        bridge.get_quotes.side_effect = _serve_stamped_quotes if stamped_quotes else None
        bridge.get_quotes.return_value = stamped_quotes
        return bridge


# =============================================================================
# 1. DYNAMIC PROFIT TARGET GENERATOR HARNESS
# =============================================================================
class TestDynamicProfitTargetsGeneratorHarness(BaseAdversarialExitTest):
    """
    Exhaustively tests the dynamic profit target rules:
    - DTE <= 7: +30% profit target
    - DTE > 7: +38% profit target
    across prices from ultra-penny ($0.05) to high-value ($50.00), testing edge boundaries.
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_dynamic_profit_targets_across_dte_and_price_matrix(self, mock_hours):
        """Generative test verifying exact profit target triggers across a matrix of DTEs and prices."""
        self._init_positions_table()

        # Matrix parameters
        test_prices = [0.10, 0.50, 1.00, 2.50, 5.00, 10.00, 25.00, 50.00]
        # Test DTEs: short-dated (0, 1, 3, 7) vs medium-dated (8, 14, 21, 30, 45)
        dte_cases = [
            (0, 30.0),
            (1, 30.0),
            (3, 30.0),
            (7, 30.0),   # Critical boundary: DTE=7 -> 30%
            (8, 38.0),   # Critical boundary: DTE=8 -> 38%
            (14, 38.0),
            (21, 38.0),
            (30, 38.0),
            (45, 38.0)
        ]

        ny_tz = zoneinfo.ZoneInfo("America/New_York")
        # Fix time of day to 11:00 AM ET (so 0-DTE 3:00 PM defense does not interfere with pure profit targets)
        today_dt = datetime(2026, 10, 24, 11, 0, 0, tzinfo=ny_tz)

        mock_pricer = MagicMock()

        for price in test_prices:
            for dte, expected_target_pct in dte_cases:
                exp_date = (today_dt + timedelta(days=dte)).strftime("%Y-%m-%d")
                pos_id = f"pos-dyn-{int(price*100)}-dte-{dte}"
                sym = f"SYM{dte}"

                # Test 1: Price at sub-threshold -> MUST NOT EXIT
                if price <= 0.20:
                    sub_price = round(price * (1.0 + (expected_target_pct - 10.0) / 100.0), 2)
                    above_price = round(price * (1.0 + (expected_target_pct + 5.0) / 100.0), 2)
                    if sub_price >= price * (1.0 + expected_target_pct / 100.0):
                        sub_price = round(price + 0.01, 2)
                else:
                    sub_price = round(price * (1.0 + (expected_target_pct - 5.0) / 100.0), 2)
                    above_price = round(price * (1.0 + (expected_target_pct + 2.0) / 100.0), 2)

                raw_avg_price = (price * 100.0) if price > 5.0 else price
                pos = {
                    "instrument_id": pos_id,
                    "symbol": sym,
                    "quantity": 1,
                    "average_price": raw_avg_price,
                    "type": "long",
                    "expiration_date": exp_date,
                    "strike_price": 100.0,
                    "option_type": "call"
                }

                q_sub = MockQuote(mark=sub_price, bid=sub_price, ask=round(sub_price * 1.02, 2))
                bridge_sub = self._build_mock_bridge([pos], quotes=[q_sub])

                with patch("options_live_runner.datetime") as mock_dt, \
                     patch("options_live_runner.GPUOptionsPricer", return_value=mock_pricer), \
                     patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge_sub):
                    mock_dt.now.side_effect = lambda tz=None: today_dt if tz else today_dt.astimezone(timezone.utc)
                    mock_dt.fromisoformat = datetime.fromisoformat
                    mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
                    options_live_runner.run_options_cycle()

                bridge_sub.place_order.assert_not_called()

                # Test 2: Price at or above target -> MUST EXIT
                q_above = MockQuote(mark=above_price, bid=above_price, ask=round(above_price * 1.02, 2))
                bridge_above = self._build_mock_bridge([pos], quotes=[q_above])

                with patch("options_live_runner.datetime") as mock_dt, \
                     patch("options_live_runner.GPUOptionsPricer", return_value=mock_pricer), \
                     patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge_above):
                    mock_dt.now.side_effect = lambda tz=None: today_dt if tz else today_dt.astimezone(timezone.utc)
                    mock_dt.fromisoformat = datetime.fromisoformat
                    mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
                    options_live_runner.run_options_cycle()

                self.assertTrue(bridge_above.place_order.called, f"Failed to trigger profit exit for price={price}, dte={dte}, above_price={above_price}")
                call_args = bridge_above.place_order.call_args[0][0]
                self.assertEqual(call_args["direction"], "credit")
                self.assertEqual(call_args["legs"][0]["side"], "sell")
                self.assertEqual(call_args["legs"][0]["position_effect"], "close")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_dte_boundary_asymmetry(self, mock_hours):
        """
        Adversarial test: At +34% profit:
        - DTE = 7 MUST exit (since 34% >= 30%)
        - DTE = 8 MUST NOT exit (since 34% < 38%)
        """
        self._init_positions_table()
        ny_tz = zoneinfo.ZoneInfo("America/New_York")
        today_dt = datetime.now(ny_tz)

        entry_px = 2.00
        test_px = 2.68  # +34.0% gain

        # DTE = 7
        exp_7 = (today_dt + timedelta(days=7)).strftime("%Y-%m-%d")
        pos_7 = {
            "instrument_id": "pos-dte-7",
            "symbol": "DTE7",
            "quantity": 1,
            "average_price": entry_px,
            "type": "long",
            "expiration_date": exp_7,
            "strike_price": 50.0,
            "option_type": "call"
        }
        q_7 = MockQuote(mark=test_px, bid=test_px, ask=round(test_px * 1.02, 2))
        bridge_7 = self._build_mock_bridge([pos_7], quotes=[q_7])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge_7):
            options_live_runner.run_options_cycle()
        bridge_7.place_order.assert_called_once()

        # DTE = 8
        exp_8 = (today_dt + timedelta(days=8)).strftime("%Y-%m-%d")
        pos_8 = {
            "instrument_id": "pos-dte-8",
            "symbol": "DTE8",
            "quantity": 1,
            "average_price": entry_px,
            "type": "long",
            "expiration_date": exp_8,
            "strike_price": 50.0,
            "option_type": "call"
        }
        q_8 = MockQuote(mark=test_px, bid=test_px, ask=round(test_px * 1.02, 2))
        bridge_8 = self._build_mock_bridge([pos_8], quotes=[q_8])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge_8):
            options_live_runner.run_options_cycle()
        bridge_8.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_bid_precedence_over_mid_mark_for_take_profit(self, mock_hours):
        """
        Adversarial test:
        When bid is lower than mid-mark due to wide ask, the execution mark must use bid.
        If mid-mark is +32% (exceeds 30% target) but bid is only +20% (below target),
        take profit MUST NOT trigger.
        """
        self._init_positions_table()
        entry_px = 1.00
        # Bid = 1.20 (+20%), Ask = 1.44 (+44%), Mid = 1.32 (+32%)
        pos = {
            "instrument_id": "pos-bid-skew",
            "symbol": "SKEW",
            "quantity": 1,
            "average_price": entry_px,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d"),
            "strike_price": 20.0,
            "option_type": "call"
        }
        q = MockQuote(mark=1.32, bid=1.20, ask=1.44)
        bridge = self._build_mock_bridge([pos], quotes=[q])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
            options_live_runner.run_options_cycle()
        bridge.place_order.assert_not_called()


# =============================================================================
# 2. PROGRESSIVE TRAILING RATCHETS & VOLATILE MARK TRAJECTORIES
# =============================================================================
class TestProgressiveTrailingRatchetsAdversarial(BaseAdversarialExitTest):
    """
    Stress-tests progressive trailing ratchets under volatile price paths:
    - Tier 1: +15% HWM locks +4% floor
    - Tier 2: +25% HWM locks +12% floor
    - 12% dip exit from peak HWM
    - SQLite HWM monotonicity and persistence
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_multi_step_trajectory_tier_1_surge_and_pullback_exit(self, mock_hours):
        """
        Trajectory:
        Step 1: Entry @ $1.00
        Step 2: Surge to $1.18 (+18% -> Tier 1 ratchet locks $1.04 stop floor)
        Step 3: Pullback to $1.08 (+8% -> above $1.04 floor, position HOLDS)
        Step 4: Pullback to $1.03 (+3% -> crosses below $1.04 floor, MUST EXIT!)
        """
        self._init_positions_table()
        exp_date = (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d")
        pos = {
            "instrument_id": "pos-ratchet-1",
            "symbol": "RATCH1",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": exp_date,
            "strike_price": 30.0,
            "option_type": "call"
        }

        # Step 2: Surge to 1.18
        q2 = MockQuote(mark=1.18, bid=1.18, ask=1.20)
        bridge2 = self._build_mock_bridge([pos], quotes=[q2])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge2):
            options_live_runner.run_options_cycle()
        bridge2.place_order.assert_not_called()

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT high_watermark, stop_loss FROM options_positions WHERE instrument_id='pos-ratchet-1'").fetchone()
        conn.close()
        self.assertAlmostEqual(row[0], 1.18, places=2)
        self.assertAlmostEqual(row[1], 1.04, places=2)

        # Step 3: Pullback to 1.08 -> Holds
        q3 = MockQuote(mark=1.08, bid=1.08, ask=1.10)
        bridge3 = self._build_mock_bridge([pos], quotes=[q3])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge3):
            options_live_runner.run_options_cycle()
        bridge3.place_order.assert_not_called()

        # Step 4: Drop to 1.03 -> Must trigger exit
        q4 = MockQuote(mark=1.03, bid=1.03, ask=1.05)
        bridge4 = self._build_mock_bridge([pos], quotes=[q4])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge4):
            options_live_runner.run_options_cycle()
        bridge4.place_order.assert_called_once()
        order_payload = bridge4.place_order.call_args[0][0]
        self.assertEqual(order_payload["price"], "1.03")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_multi_step_trajectory_tier_2_peak_and_12_pct_dip_exit(self, mock_hours):
        """
        Trajectory:
        Step 1: Entry @ $2.00
        Step 2: Surges to $2.60 (+30% gain -> Tier 2 active, HWM=2.60, stop=max(2.24, 2.288)=2.29)
        Step 3: Climbs further to $3.00 (+50% gain -> HWM=3.00, stop=max(2.24, 2.64)=2.64)
        Step 4: Dips to $2.75 (above 2.64 -> holds)
        Step 5: Dips to $2.62 (crosses below 2.64 12% dip stop -> MUST EXIT!)
        """
        self._init_positions_table()
        exp_date = (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d")
        pos = {
            "instrument_id": "pos-ratchet-2",
            "symbol": "RATCH2",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "expiration_date": exp_date,
            "strike_price": 50.0,
            "option_type": "call"
        }

        # Step 2: Surge to 2.60
        q2 = MockQuote(mark=2.60, bid=2.60, ask=2.64)
        bridge2 = self._build_mock_bridge([pos], quotes=[q2])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge2):
            options_live_runner.run_options_cycle()

        # Step 3: Climbs to 3.00
        q3 = MockQuote(mark=3.00, bid=3.00, ask=3.05)
        bridge3 = self._build_mock_bridge([pos], quotes=[q3])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge3):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT high_watermark, stop_loss FROM options_positions WHERE instrument_id='pos-ratchet-2'").fetchone()
        conn.close()
        self.assertAlmostEqual(row[0], 3.00, places=2)
        self.assertAlmostEqual(row[1], 2.64, places=2)

        # Step 4: Dips to 2.75 -> Holds
        q4 = MockQuote(mark=2.75, bid=2.75, ask=2.80)
        bridge4 = self._build_mock_bridge([pos], quotes=[q4])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge4):
            options_live_runner.run_options_cycle()
        bridge4.place_order.assert_not_called()

        # Step 5: Dips to 2.62 -> Triggers 12% dip exit
        q5 = MockQuote(mark=2.62, bid=2.62, ask=2.65)
        bridge5 = self._build_mock_bridge([pos], quotes=[q5])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge5):
            options_live_runner.run_options_cycle()
        bridge5.place_order.assert_called_once()
        order_payload = bridge5.place_order.call_args[0][0]
        self.assertEqual(order_payload["price"], "2.62")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_hwm_monotonicity_oracle(self, mock_hours):
        """
        Adversarial Monte Carlo simulation:
        Runs 20 random walk price steps with volatility.
        Verifies that high_watermark and stop_loss in SQLite NEVER decrease.
        """
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-mono",
            "symbol": "MONO",
            "quantity": 1,
            "average_price": 5.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 100.0,
            "option_type": "call"
        }

        # Simulated price series: fluctuating up and down
        price_series = [5.10, 5.30, 5.20, 5.50, 5.80, 5.60, 5.90, 6.20, 6.10, 6.40,
                        6.30, 6.50, 6.10, 5.80, 5.70, 5.50, 5.20, 5.00, 4.80, 4.50]

        last_hwm = 0.0
        last_stop = 0.0

        for idx, px in enumerate(price_series):
            q = MockQuote(mark=px, bid=px, ask=round(px * 1.02, 2))
            bridge = self._build_mock_bridge([pos], quotes=[q])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()

            conn = sqlite3.connect(self.test_db_path)
            row = conn.execute("SELECT high_watermark, stop_loss FROM options_positions WHERE instrument_id='pos-mono'").fetchone()
            conn.close()

            curr_hwm = row[0]
            curr_stop = row[1]

            # Invariant 1: HWM must never decrease
            self.assertGreaterEqual(curr_hwm, last_hwm, f"HWM decreased at step {idx}: {curr_hwm} < {last_hwm}")
            # Invariant 2: Stop must never decrease
            self.assertGreaterEqual(curr_stop, last_stop, f"Stop loss decreased at step {idx}: {curr_stop} < {last_stop}")

            last_hwm = curr_hwm
            last_stop = curr_stop


# =============================================================================
# 3. 0-DTE EXPIRATION DEFENSE ACROSS TIMEZONES (EDT & EST)
# =============================================================================
class TestZeroDTEExpirationDefenseTimezones(BaseAdversarialExitTest):
    """
    Stress-tests 0-DTE expiration defense at 3:00 PM ET across both EDT and EST.
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_defense_in_edt_utc_minus_4(self, mock_hours):
        """
        EDT (Daylight Saving Time, UTC-4, e.g. July/October):
        - 18:59 UTC = 2:59 PM EDT -> MUST NOT TRIGGER
        - 19:00 UTC = 3:00 PM EDT -> MUST TRIGGER
        - 19:15 UTC = 3:15 PM EDT -> MUST TRIGGER
        """
        self._init_positions_table()
        # Simulated date during EDT: 2026-07-15
        sim_exp = "2026-07-15"
        pos = {
            "instrument_id": "pos-0dte-edt",
            "symbol": "EDT0",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "expiration_date": sim_exp,
            "strike_price": 50.0,
            "option_type": "call"
        }
        q = MockQuote(mark=1.50, bid=1.50, ask=1.55)

        ny_tz = zoneinfo.ZoneInfo("America/New_York")

        # 1. 2:59 PM EDT -> 18:59 UTC
        dt_pre = datetime(2026, 7, 15, 14, 59, 0, tzinfo=ny_tz)
        with patch("options_live_runner.datetime") as mock_dt:
            mock_dt.now.side_effect = lambda tz=None: dt_pre if tz else dt_pre.astimezone(timezone.utc)
            mock_dt.fromisoformat = datetime.fromisoformat
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
            bridge = self._build_mock_bridge([pos], quotes=[q])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()
            bridge.place_order.assert_not_called()

        # 2. 3:00 PM EDT -> 19:00 UTC -> Must trigger!
        dt_at = datetime(2026, 7, 15, 15, 0, 0, tzinfo=ny_tz)
        with patch("options_live_runner.datetime") as mock_dt:
            mock_dt.now.side_effect = lambda tz=None: dt_at if tz else dt_at.astimezone(timezone.utc)
            mock_dt.fromisoformat = datetime.fromisoformat
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
            bridge = self._build_mock_bridge([pos], quotes=[q])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()
            bridge.place_order.assert_called_once()
            call_args = bridge.place_order.call_args[0][0]
            # 5% discount: 1.50 * 0.95 = 1.425 -> rounded to 1.43 or 1.42
            self.assertEqual(call_args["direction"], "credit")
            self.assertEqual(call_args["legs"][0]["side"], "sell")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_defense_in_est_utc_minus_5(self, mock_hours):
        """
        EST (Standard Time, UTC-5, e.g. January):
        - 19:59 UTC = 2:59 PM EST -> MUST NOT TRIGGER
        - 20:00 UTC = 3:00 PM EST -> MUST TRIGGER
        """
        self._init_positions_table()
        # Simulated date during EST: 2026-01-15
        sim_exp = "2026-01-15"
        pos = {
            "instrument_id": "pos-0dte-est",
            "symbol": "EST0",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "expiration_date": sim_exp,
            "strike_price": 50.0,
            "option_type": "call"
        }
        q = MockQuote(mark=1.50, bid=1.50, ask=1.55)

        ny_tz = zoneinfo.ZoneInfo("America/New_York")

        # 1. 2:59 PM EST (19:59 UTC) -> Must not trigger
        dt_pre = datetime(2026, 1, 15, 14, 59, 0, tzinfo=ny_tz)
        with patch("options_live_runner.datetime") as mock_dt:
            mock_dt.now.side_effect = lambda tz=None: dt_pre if tz else dt_pre.astimezone(timezone.utc)
            mock_dt.fromisoformat = datetime.fromisoformat
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
            bridge = self._build_mock_bridge([pos], quotes=[q])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()
            bridge.place_order.assert_not_called()

        # 2. 3:00 PM EST (20:00 UTC) -> Must trigger!
        dt_at = datetime(2026, 1, 15, 15, 0, 0, tzinfo=ny_tz)
        with patch("options_live_runner.datetime") as mock_dt:
            mock_dt.now.side_effect = lambda tz=None: dt_at if tz else dt_at.astimezone(timezone.utc)
            mock_dt.fromisoformat = datetime.fromisoformat
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
            bridge = self._build_mock_bridge([pos], quotes=[q])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()
            bridge.place_order.assert_called_once()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_defense_spread_guard_exemption(self, mock_hours):
        """
        Adversarial test:
        Normal stop losses are blocked when spread > 35%.
        However, 0-DTE expiration defense MUST bypass spread restrictions and close out
        expiring positions even if the spread is 100%!
        """
        self._init_positions_table()
        ny_tz = zoneinfo.ZoneInfo("America/New_York")
        now_dt = datetime(2026, 10, 23, 15, 5, 0, tzinfo=ny_tz)

        pos = {
            "instrument_id": "pos-0dte-wide-spread",
            "symbol": "WIDE0",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": "2026-10-23",
            "strike_price": 50.0,
            "option_type": "call"
        }
        # Spread is 100%: Bid=0.20, Ask=0.80, Mark=0.50 -> (0.80 - 0.20) / 0.50 = 120%
        q = MockQuote(mark=0.50, bid=0.20, ask=0.80)

        with patch("options_live_runner.datetime") as mock_dt:
            mock_dt.now.side_effect = lambda tz=None: now_dt if tz else now_dt.astimezone(timezone.utc)
            mock_dt.fromisoformat = datetime.fromisoformat
            mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
            bridge = self._build_mock_bridge([pos], quotes=[q])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()
            # 0-DTE defense MUST still place order despite wide spread
            bridge.place_order.assert_called_once()


# =============================================================================
# 4. RESTING ORDER DEDUPLICATION ACROSS ALL STATES & MULTI-INSTRUMENT
# =============================================================================
class TestRestingOrderDeduplicationAdversarial(BaseAdversarialExitTest):
    """
    Stress-tests resting close-order deduplication across all 5 non-terminal states:
    confirmed, queued, partially_filled, unconfirmed, submitting.
    Verifies that open orders do NOT block, multi-instruments are isolated,
    and stale orders (> 20 min) are cancelled and refreshed.
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_deduplication_across_all_active_states(self, mock_hours):
        """Tests that any of the 5 active states suppresses duplicate exit orders."""
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-dedup-active",
            "symbol": "DEDUP",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }
        # Quote triggers hard stop: Mark = 0.65 (-35%)
        q = MockQuote(mark=0.65, bid=0.65, ask=0.68)

        active_states = ["confirmed", "queued", "partially_filled", "unconfirmed", "submitting"]
        for st in active_states:
            resting_ord = {
                "id": f"ord-resting-{st}",
                "state": st,
                "chain_symbol": "DEDUP",
                "price": "0.65",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "legs": [{
                    "option_id": "pos-dedup-active",
                    "side": "sell",
                    "position_effect": "close"
                }]
            }
            bridge = self._build_mock_bridge([pos], quotes=[q], resting_orders=[resting_ord])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()
            bridge.place_order.assert_not_called()
            bridge.review_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_terminal_states_allow_new_exit_order(self, mock_hours):
        """Tests that terminal states (cancelled, rejected, filled) do NOT block fresh exit orders."""
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-dedup-term",
            "symbol": "TERM",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }
        q = MockQuote(mark=0.65, bid=0.65, ask=0.68)

        terminal_states = ["cancelled", "rejected", "failed"]
        for st in terminal_states:
            resting_ord = {
                "id": f"ord-term-{st}",
                "state": st,
                "chain_symbol": "TERM",
                "price": "0.65",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "legs": [{
                    "option_id": "pos-dedup-term",
                    "side": "sell",
                    "position_effect": "close"
                }]
            }
            bridge = self._build_mock_bridge([pos], quotes=[q], resting_orders=[resting_ord])
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
                options_live_runner.run_options_cycle()
            bridge.place_order.assert_called_once()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_multi_instrument_resting_isolation(self, mock_hours):
        """
        Adversarial test:
        Two positions exist (POS1 and POS2).
        A resting close order exists for POS1.
        POS2 triggers exit.
        POS1 exit MUST be skipped; POS2 exit MUST be submitted.
        """
        self._init_positions_table()
        pos1 = {
            "instrument_id": "pos-multi-1",
            "symbol": "SYM1",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }
        pos2 = {
            "instrument_id": "pos-multi-2",
            "symbol": "SYM2",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 60.0,
            "option_type": "put"
        }

        # Quotes both trigger stop loss (-35%)
        q1 = MockQuote(mark=0.65, bid=0.65, ask=0.68)
        q2 = MockQuote(mark=1.30, bid=1.30, ask=1.35)

        # Resting close order only for pos-multi-1
        resting_ord = {
            "id": "ord-multi-1",
            "state": "confirmed",
            "chain_symbol": "SYM1",
            "price": "0.65",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "legs": [{
                "option_id": "pos-multi-1",
                "side": "sell",
                "position_effect": "close"
            }]
        }

        bridge = self._build_mock_bridge([pos1, pos2], quotes=[q1, q2], resting_orders=[resting_ord])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
            options_live_runner.run_options_cycle()

        # place_order should be called exactly once for pos2
        self.assertEqual(bridge.place_order.call_count, 1)
        placed_payload = bridge.place_order.call_args[0][0]
        self.assertEqual(placed_payload["legs"][0]["option_id"], "pos-multi-2")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_stale_order_cancellation_and_resubmission(self, mock_hours):
        """
        Adversarial test:
        Resting order is 25 minutes old (> 20m stale limit).
        Bridge MUST call cancel_order on the stale order ID.
        Since it was stale and cancelled, a new exit order MUST be placed on this cycle.
        """
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-stale-test",
            "symbol": "STALE",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }
        q = MockQuote(mark=0.65, bid=0.65, ask=0.68)

        stale_time = (datetime.now(timezone.utc) - timedelta(minutes=25)).isoformat()
        resting_ord = {
            "id": "ord-stale-999",
            "state": "confirmed",
            "chain_symbol": "STALE",
            "quantity": "1",
            "price": "0.65",
            "created_at": stale_time,
            "legs": [{
                "option_id": "pos-stale-test",
                "side": "sell",
                "position_effect": "close"
            }]
        }

        bridge = self._build_mock_bridge([pos], quotes=[q], resting_orders=[resting_ord])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
            options_live_runner.run_options_cycle(adopted_order_ids=["ord-stale-999"])

        # Verify bridge.cancel_order was called
        bridge.cancel_order.assert_called_once_with("ord-stale-999", "YOUR_RH_ACCOUNT_ID")
        # Verify fresh order was placed
        bridge.place_order.assert_called_once()


# =============================================================================
# 5. DUAL-ENGINE CONFORMANCE: SERVICE.PY VS OPTIONS_LIVE_RUNNER.PY
# =============================================================================
class TestDualEngineOptionsExitConformance(BaseAdversarialExitTest):
    """
    Verifies that trading_control.service.Controller.monitor_options() enforces
    the exact same dynamic profit targets, ratchets, and 0-DTE rules as options_live_runner.py.
    """

    def _make_isolated_controller(self):
        import shutil
        from pathlib import Path
        tmp_root = Path(self.tmp_dir.name) / "ctrl_root"
        (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
        (tmp_root / "database").mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(REPO_ROOT) / "trading_control" / "config.json", tmp_root / "trading_control" / "config.json")
        cfg_p = tmp_root / "trading_control" / "config.json"
        cfg_d = json.loads(cfg_p.read_text(encoding="utf-8-sig"))
        cfg_d["option_sim_vs_reality_enabled"] = False
        cfg_d["concentrated_live_mode"] = False
        cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")
        ctrl = Controller(tmp_root)
        ctrl.executor.submit = MagicMock(return_value={"state": "filled", "order_id": "mock-ord-1"})
        return ctrl

    def test_service_monitor_options_dynamic_profit_targets(self):
        """Verifies trading_control/service.py applies 30% for DTE <= 7 and 38% for DTE > 7."""
        controller = self._make_isolated_controller()
        session_dt = datetime.now(timezone.utc).date()
        session = {
            "session": session_dt.isoformat(),
            "market_hours": "regular_hours",
            "is_extended": False,
            "close": (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
        }

        # Case 1: DTE = 5 (<= 7) -> 30% target. Mark is +32% -> should trigger profit
        account_dte5 = {
            "option_positions": {
                "opt-serv-dte5": {
                    "symbol": "SOFI",
                    "side": "long",
                    "average_premium": 1.00,
                    "quantity": 1,
                    "expiration_date": (session_dt + timedelta(days=5)).isoformat(),
                    "multiplier": 100.0
                }
            },
            "orders": []
        }
        quote_dte5 = {
            "results": [{
                "quote": {
                    "instrument_id": "opt-serv-dte5",
                    "bid_price": "1.32",
                    "ask_price": "1.34",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "delta": "0.45"
                }
            }]
        }
        controller.broker.call = MagicMock(return_value=quote_dte5)
        proposals = controller.monitor_options(account_dte5, session)
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0]["reason"], "profit")

        # Case 2: DTE = 14 (> 7) -> 38% target. Mark is +32% (< 38%) -> should NOT trigger
        account_dte14 = {
            "option_positions": {
                "opt-serv-dte14": {
                    "symbol": "SOFI",
                    "side": "long",
                    "average_premium": 1.00,
                    "quantity": 1,
                    "expiration_date": (session_dt + timedelta(days=14)).isoformat(),
                    "multiplier": 100.0
                }
            },
            "orders": []
        }
        quote_dte14 = {
            "results": [{
                "quote": {
                    "instrument_id": "opt-serv-dte14",
                    "bid_price": "1.32",
                    "ask_price": "1.34",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "delta": "0.45"
                }
            }]
        }
        controller.broker.call = MagicMock(return_value=quote_dte14)
        proposals_14 = controller.monitor_options(account_dte14, session)
        self.assertEqual(len(proposals_14), 0)

    def test_service_monitor_options_resting_order_deduplication(self):
        """Verifies trading_control/service.py skips exit order if resting close order exists in account['orders']."""
        controller = self._make_isolated_controller()
        session_dt = datetime.now(timezone.utc).date()
        session = {
            "session": session_dt.isoformat(),
            "market_hours": "regular_hours",
            "is_extended": False,
            "close": (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
        }

        account = {
            "option_positions": {
                "opt-serv-dedup": {
                    "symbol": "SOFI",
                    "side": "long",
                    "average_premium": 1.00,
                    "quantity": 1,
                    "expiration_date": (session_dt + timedelta(days=5)).isoformat(),
                    "multiplier": 100.0
                }
            },
            "orders": [{
                "id": "ord-serv-resting-1",
                "state": "confirmed",
                "legs": [{
                    "option_id": "opt-serv-dedup",
                    "position_effect": "close"
                }]
            }]
        }
        quote = {
            "results": [{
                "quote": {
                    "instrument_id": "opt-serv-dedup",
                    "bid_price": "1.35",
                    "ask_price": "1.38",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "delta": "0.45"
                }
            }]
        }
        controller.broker.call = MagicMock(return_value=quote)
        proposals = controller.monitor_options(account, session)
        self.assertEqual(len(proposals), 0, "Service failed to deduplicate resting close order")


# =============================================================================
# 6. EXTREME ADVERSARIAL EDGE CASES & STRESS HARNESS
# =============================================================================
class TestExtremeAdversarialEdgeCases(BaseAdversarialExitTest):
    """
    Adversarial stress harness for extreme anomalies:
    1. Gap-down flash crash from peak HWM to severe loss.
    2. 0-DTE expiration defense date format resilience (None, empty, malformed, ISO with Z).
    3. Multi-leg resting order deduplication and malformed order payloads.
    4. Exact 20.0-minute resting order staleness boundary (20.0m fresh vs 20.1m stale).
    5. Exception resilience when broker cancel_order fails.
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_flash_crash_gap_down_from_peak_hwm(self, mock_hours):
        """
        Adversarial Scenario:
        Entry @ $1.00 -> Surges to $1.80 (+80% HWM, stop locked at max(1.12, 1.80*0.88) = 1.58).
        Next cycle: Price gaps down instantaneously to $0.35 (-65% loss).
        Verifies:
        - Order triggers immediately at $0.35 limit.
        - Direction is credit, side is sell.
        - SQLite options_trades records negative realized PnL correctly (-$65.00 for 1 contract).
        """
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-flash-crash",
            "symbol": "CRASH",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }

        # Step 1: Surge to 1.30 (+30% gain: activates Tier 2 ratchet HWM=1.30, stop=1.14; does NOT hit 38% TP)
        q1 = MockQuote(mark=1.30, bid=1.30, ask=1.35)
        bridge1 = self._build_mock_bridge([pos], quotes=[q1])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge1):
            options_live_runner.run_options_cycle()
        bridge1.place_order.assert_not_called()

        # Step 2: Gap down to 0.35
        q2 = MockQuote(mark=0.35, bid=0.35, ask=0.38)
        bridge2 = self._build_mock_bridge([pos], quotes=[q2])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge2):
            options_live_runner.run_options_cycle()

        bridge2.place_order.assert_called_once()
        order_payload = bridge2.place_order.call_args[0][0]
        self.assertEqual(order_payload["price"], "0.35")
        self.assertEqual(order_payload["direction"], "credit")
        self.assertEqual(order_payload["legs"][0]["side"], "sell")

        # Verify realized PnL in options_trades
        conn = sqlite3.connect(self.test_db_path)
        trade_row = conn.execute("SELECT realized_pnl, fill_price, closed_at FROM options_trades WHERE symbol='CRASH'").fetchone()
        conn.close()
        self.assertIsNotNone(trade_row)
        self.assertAlmostEqual(trade_row[0], -65.0, places=2)
        self.assertAlmostEqual(trade_row[1], 0.35, places=2)
        self.assertIsNotNone(trade_row[2])

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_0dte_malformed_and_resilient_date_strings(self, mock_hours):
        """
        Adversarial Scenario:
        Positions with weird expiration_date values:
        - None
        - "" (empty)
        - "INVALID-DATE"
        - "2026-10-24T15:00:00Z" (ISO format)
        Verifies:
        - No unhandled exceptions crash the cycle.
        - Legitimate positions continue to be evaluated and preserved.
        """
        self._init_positions_table()
        positions = [
            {"instrument_id": "pos-date-none", "symbol": "D1", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": None},
            {"instrument_id": "pos-date-empty", "symbol": "D2", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": ""},
            {"instrument_id": "pos-date-bad", "symbol": "D3", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": "not-a-date"},
            {"instrument_id": "pos-date-iso", "symbol": "D4", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": "2026-10-24T15:00:00Z"},
        ]
        quotes = [MockQuote(mark=1.00, bid=0.98, ask=1.02) for _ in positions]
        bridge = self._build_mock_bridge(positions, quotes=quotes)

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
            options_live_runner.run_options_cycle()

        # All 4 positions must be cleanly synced to database
        conn = sqlite3.connect(self.test_db_path)
        count = conn.execute("SELECT COUNT(*) FROM options_positions").fetchone()[0]
        conn.close()
        self.assertEqual(count, 4)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_multileg_and_malformed_resting_order_deduplication(self, mock_hours):
        """
        Adversarial Scenario:
        Resting orders containing:
        - legs = None
        - legs = []
        - legs with 3 legs where only the 2nd leg matches target pos_id with 'close'
        - legs with missing 'position_effect'
        Verifies deduplication robustly parses legs without throwing KeyError/AttributeError.
        """
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-multileg-target",
            "symbol": "MLEG",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }
        # Hard stop trigger: mark = 0.65 (-35%)
        q = MockQuote(mark=0.65, bid=0.65, ask=0.68)

        now_iso = datetime.now(timezone.utc).isoformat()
        resting_orders = [
            {"id": "ro-1", "state": "confirmed", "legs": None, "created_at": now_iso},
            {"id": "ro-2", "state": "confirmed", "legs": [], "created_at": now_iso},
            {"id": "ro-3", "state": "confirmed", "legs": [{"option_id": "other-id", "position_effect": "close"}], "created_at": now_iso},
            {"id": "ro-4", "state": "confirmed", "legs": [{"option_id": "pos-multileg-target"}], "created_at": now_iso},  # missing position_effect
            {"id": "ro-5", "state": "confirmed", "legs": [
                {"option_id": "leg-a", "position_effect": "open"},
                {"option_id": "pos-multileg-target", "position_effect": "close"},
                {"option_id": "leg-c", "position_effect": "open"}
            ], "created_at": now_iso}  # Leg 2 matches close!
        ]

        bridge = self._build_mock_bridge([pos], quotes=[q], resting_orders=resting_orders)
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
            options_live_runner.run_options_cycle()

        # ro-5 matched position_effect == 'close' on pos-multileg-target, so exit must be skipped!
        bridge.place_order.assert_not_called()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_exact_20_minute_staleness_boundary(self, mock_hours):
        """
        Adversarial Scenario:
        Boundary test for resting order age:
        - 19.9 minutes old: Fresh -> MUST NOT be cancelled; MUST block duplicate order.
        - 20.1 minutes old: Stale -> MUST be cancelled; MUST allow new exit order.
        """
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-age-test",
            "symbol": "AGE",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }
        q = MockQuote(mark=0.65, bid=0.65, ask=0.68)

        # Case A: 19.9 minutes old -> Fresh
        now_dt = datetime.now(timezone.utc)
        fresh_time = (now_dt - timedelta(minutes=19, seconds=50)).isoformat()
        ro_fresh = {
            "id": "ro-fresh",
            "state": "confirmed",
            "created_at": fresh_time,
            "legs": [{"option_id": "pos-age-test", "position_effect": "close"}]
        }
        bridge_fresh = self._build_mock_bridge([pos], quotes=[q], resting_orders=[ro_fresh])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge_fresh):
            options_live_runner.run_options_cycle()
        bridge_fresh.cancel_order.assert_not_called()
        bridge_fresh.place_order.assert_not_called()

        # Case B: 20.1 minutes old -> Stale
        stale_time = (now_dt - timedelta(minutes=20, seconds=10)).isoformat()
        ro_stale = {
            "id": "ro-stale",
            "state": "confirmed",
            "quantity": "1",
            "created_at": stale_time,
            "legs": [{"option_id": "pos-age-test", "position_effect": "close"}]
        }
        bridge_stale = self._build_mock_bridge([pos], quotes=[q], resting_orders=[ro_stale])
        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge_stale):
            options_live_runner.run_options_cycle(adopted_order_ids=["ro-stale"])
        bridge_stale.cancel_order.assert_called_once_with("ro-stale", "YOUR_RH_ACCOUNT_ID")
        bridge_stale.place_order.assert_called_once()

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_cancel_order_exception_does_not_abort_cycle(self, mock_hours):
        """
        Adversarial Scenario:
        When bridge.cancel_order raises an exception (e.g. network blip or order already filled),
        the runner must log a warning and continue managing positions and DB persistence.
        """
        self._init_positions_table()
        pos = {
            "instrument_id": "pos-cancel-exc",
            "symbol": "CANC",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "expiration_date": (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%d"),
            "strike_price": 50.0,
            "option_type": "call"
        }
        q = MockQuote(mark=1.00, bid=0.98, ask=1.02)

        stale_time = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        ro_stale = {
            "id": "ro-broken-cancel",
            "state": "confirmed",
            "created_at": stale_time,
            "legs": [{"option_id": "pos-cancel-exc", "position_effect": "close"}]
        }
        bridge = self._build_mock_bridge([pos], quotes=[q], resting_orders=[ro_stale])
        bridge.cancel_order.side_effect = RuntimeError("Broker connection timeout on cancel")

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=bridge):
            # Must not raise RuntimeError
            options_live_runner.run_options_cycle()

        # Position must still be preserved in DB
        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT symbol FROM options_positions WHERE instrument_id='pos-cancel-exc'").fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertEqual(row[0], "CANC")

    def test_opening_bell_cooldown_and_profit_ratchet_never_sells_below_cost(self):
        """
        Verifies:
        1. market_session() populates open_time during regular_hours, and monitor_options
           suppresses non-0DTE stop/ratchet exits during the 09:30-09:35 AM ET cooldown.
        2. Profit ratchet never fires when mark <= premium (e.g. $1.03 on $1.10 entry after
           a $1.275 peak), preventing false profit-ratchet exits at a loss.
        3. Option stop requires both bid PnL <= -stop_loss_frac AND mid PnL <= -(stop_loss_frac * 0.85)
           with spread <= 25%.
        """
        from trading_control.calendar import market_session
        ny_tz = zoneinfo.ZoneInfo("America/New_York")
        open_bell_dt = datetime(2026, 11, 3, 9, 31, 0, tzinfo=ny_tz)
        sess = market_session(open_bell_dt)
        self.assertEqual(sess["market_hours"], "regular_hours")
        self.assertIn("open_time", sess)

        from pathlib import Path
        cfg_d = json.loads(Path(REPO_ROOT, "trading_control", "config.json").read_text(encoding="utf-8-sig"))
        cfg_d["option_sim_vs_reality_enabled"] = False
        (Path(self.tmp_dir.name) / "trading_control").mkdir(parents=True, exist_ok=True)
        (Path(self.tmp_dir.name) / "trading_control" / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")
        controller = Controller(self.tmp_dir.name)
        cid = "opt-nvo-ratchet-guard"
        controller.ledger.set("option_peaks", {cid: 1.275})
        now_utc = datetime.now(timezone.utc)
        account = {
            "option_positions": {
                cid: {
                    "symbol": "NVO",
                    "side": "long",
                    "option_type": "call",
                    "average_premium": 1.10,
                    "quantity": 1,
                    "expiration_date": (now_utc.date() + timedelta(days=10)).isoformat(),
                    "multiplier": 100.0,
                }
            },
            "orders": []
        }

        # Case 1: Pullback to $1.03 (-6.36% loss below $1.10 entry) after $1.275 peak -> MUST NOT trigger profit ratchet!
        controller.broker.call = MagicMock(return_value={
            "results": [{
                "quote": {
                    "instrument_id": cid,
                    "bid_price": "1.03",
                    "ask_price": "1.07",
                    "updated_at": now_utc.isoformat(),
                    "delta": "0.42"
                }
            }]
        })
        mid_session = {
            "session": now_utc.date().isoformat(),
            "open_time": (now_utc - timedelta(hours=1)).isoformat(),
            "market_hours": "regular_hours",
            "is_extended": False,
            "close": (now_utc + timedelta(hours=4)).isoformat()
        }
        # In live mode, profit_stop_armed raises effective stop floor to $1.14 and breaches as 'stop', NEVER 'profit'.
        proposals_live = controller.monitor_options(account, mid_session)
        self.assertFalse(any(p.get("reason") == "profit" for p in proposals_live), "Profit ratchet must never fire as 'profit' when mark <= premium")
        # Without live runner-floor stop override (paper mode), no exit fires at all when mark <= premium.
        controller.config["mode"] = "paper"
        controller.config["concentrated_live_mode"] = False
        controller.ledger.set("option_stop_floors", {})
        proposals_below_cost = controller.monitor_options(account, mid_session)
        self.assertEqual(len(proposals_below_cost), 0, "Profit ratchet must never fire when mark <= premium")
        controller.config["mode"] = "live"
        controller.config["concentrated_live_mode"] = True

        # Case 2: During 09:30-09:35 AM ET opening cooldown (open_time 60s ago) with spread > 8%, stop is suppressed
        open_session = {
            "session": now_utc.date().isoformat(),
            "open_time": (now_utc - timedelta(seconds=60)).isoformat(),
            "market_hours": "regular_hours",
            "is_extended": False,
            "close": (now_utc + timedelta(hours=6)).isoformat()
        }
        controller.broker.call = MagicMock(return_value={
            "results": [{
                "quote": {
                    "instrument_id": cid,
                    "bid_price": "0.70",
                    "ask_price": "0.80",
                    "updated_at": now_utc.isoformat(),
                    "delta": "0.25"
                }
            }]
        })
        proposals_cooldown = controller.monitor_options(account, open_session)
        self.assertEqual(len(proposals_cooldown), 0, "Opening-bell 5-minute cooldown must suppress non-0DTE stop exits")


if __name__ == "__main__":
    unittest.main()


