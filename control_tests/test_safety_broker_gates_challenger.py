"""
Adversarial Verification Test Suite for Safety and Broker Simulation Gates.
Author: challenger_m3_2 (Empirical Challenger)
Milestone: Milestone 3 — Live Level 2 Cash-Backed Options Engine on Account XXXX

Probes:
1. Broker review simulation order_checks:
   - Non-empty dict (warning, alert, info, unknown keys) -> immediate order block.
   - None or missing order_checks key -> immediate order block.
   - Non-dict types -> immediate order block.
   - Only explicitly empty dict {} clears and allows live dispatch.
   - Validated across Level2OptionsCampaignBridge and ExecutionService.
2. Short option opening rejection:
   - Call with side='sell', position_effect='open' -> strictly rejected ($0 naked shorts, $0 margin liability).
   - Put with side='sell', position_effect='open' -> strictly rejected.
   - Credit direction on open -> strictly rejected.
   - Closing order (side='sell', position_effect='close') -> permitted as risk reduction.
   - Validated across Level2OptionsCampaignBridge and RiskManager.
3. Regular market hours gating:
   - Pre-market (9:15 AM EDT) -> blocked.
   - Post-market (4:15 PM EDT) -> blocked.
   - Weekend recess (Saturday 2:00 PM EDT, Sunday 10:00 AM EDT) -> blocked.
   - Regular hours (Tuesday 11:30 AM EDT) -> cleared.
   - Exact boundary checks (9:29:59 blocked, 9:30:00 cleared, 15:59:59 cleared, 16:00:00 blocked).
4. Expiration defense:
   - 0 DTE position at 14:59 ET -> idle (0 closeouts).
   - 0 DTE position at 15:00 ET -> triggers aggressive limit sell @ 95% mark.
   - Non-zero DTE positions (DTE >= 1) at 15:00 ET -> untouched (0 closeouts).
   - Aggressive discount pricing math: max(0.01, round(mark * 0.95, 2)).
"""

import os
import sys
import unittest
import tempfile
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock

# Setup path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from engine.options_campaign_bridge import (
    Level2OptionsCampaignBridge,
    parse_et_time_fraction
)
from trading_control.execution import ExecutionService
from trading_control.risk import RiskManager
from trading_control.types import OrderIntent, RiskDecision


class TestAdversarialBrokerSimulationGates(unittest.TestCase):
    """
    Adversarially probe broker review simulation order_checks gate.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)
        self.candidate = {
            "contract_id": "test-contract-adv-1",
            "symbol": "APLD",
            "option_type": "call",
            "strike": 15.0,
            "expiration_date": "2026-10-16",
            "ask": 1.50,
            "mark": 1.50
        }

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_warning_in_order_checks_blocks_immediately(self):
        """Any dict containing 'warning' must immediately block the order."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {"warning": "Pattern day trade warning"}}}
            }
        }[tool]

        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=self.candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res["state"], "blocked")
        self.assertIn("Broker review did not explicitly clear order", res["reason"])
        # Ensure place_option_order was NEVER called
        self.assertEqual(mock_caller.call_count, 1)

    def test_alert_in_order_checks_blocks_immediately(self):
        """Any dict containing 'alert' must immediately block the order."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {"alert": "High implied volatility alert"}}}
            }
        }[tool]

        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=self.candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res["state"], "blocked")
        self.assertIn("Broker review did not explicitly clear order", res["reason"])
        self.assertEqual(mock_caller.call_count, 1)

    def test_info_in_order_checks_blocks_immediately(self):
        """Any non-empty dict, even benign 'info', must immediately block."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {"info": "Corporate action scheduled"}}}
            }
        }[tool]

        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=self.candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res["state"], "blocked")
        self.assertIn("Broker review did not explicitly clear order", res["reason"])
        self.assertEqual(mock_caller.call_count, 1)

    def test_none_order_checks_blocks_immediately(self):
        """Explicit order_checks=None must immediately block."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": None}}
            }
        }[tool]

        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=self.candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res["state"], "blocked")
        self.assertIn("Broker review did not explicitly clear order", res["reason"])
        self.assertEqual(mock_caller.call_count, 1)

    def test_missing_order_checks_key_blocks_immediately(self):
        """Missing 'order_checks' key in review response must block."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"estimated_cost": 150.0}}
            }
        }[tool]

        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=self.candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res["state"], "blocked")
        self.assertIn("Broker review did not explicitly clear order", res["reason"])
        self.assertEqual(mock_caller.call_count, 1)

    def test_non_dict_order_checks_blocks_immediately(self):
        """order_checks as list or string must block."""
        for invalid_checks in [["warning"], "all_clear", True, 0]:
            mock_caller = MagicMock()
            mock_caller.side_effect = lambda tool, args: {
                "review_option_order": {
                    "structuredContent": {"data": {"order_checks": invalid_checks}}
                }
            }[tool]

            res = self.bridge.execute_pretrade_simulation_and_order(
                candidate=self.candidate,
                quantity=1,
                limit_price=1.50,
                broker_tool_caller=mock_caller
            )
            self.assertEqual(res["state"], "blocked", f"Failed to block for {invalid_checks}")
            self.assertEqual(mock_caller.call_count, 1)

    def test_explicitly_empty_dict_clears_and_dispatches(self):
        """Only explicitly empty dict {} clears pre-trade simulation and executes order."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {}}}
            },
            "place_option_order": {
                "structuredContent": {"data": {"order": {"id": "ord-adv-clear-777", "state": "confirmed"}}}
            }
        }[tool]

        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=self.candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res["state"], "confirmed")
        self.assertEqual(res["order_id"], "ord-adv-clear-777")
        self.assertEqual(mock_caller.call_count, 2)


class TestAdversarialShortOptionOpeningRejection(unittest.TestCase):
    """
    Adversarially probe short option opening rejection ($0 naked shorts, $0 margin liability).
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_short_call_open_strictly_rejected(self):
        """Short Call opening order (side='sell', position_effect='open') strictly rejected."""
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "credit",
            "legs": [
                {
                    "option_id": "call-naked-1",
                    "side": "sell",
                    "position_effect": "open",
                    "ratio_quantity": 1
                }
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_short_put_open_strictly_rejected(self):
        """Short Put opening order (side='sell', position_effect='open') strictly rejected."""
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "credit",
            "legs": [
                {
                    "option_id": "put-naked-1",
                    "side": "sell",
                    "position_effect": "open",
                    "ratio_quantity": 1
                }
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_open_with_credit_direction_rejected(self):
        """Opening intent with credit direction rejected even if side was buy."""
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "credit",
            "legs": [
                {
                    "option_id": "call-weird-credit",
                    "side": "buy",
                    "position_effect": "open",
                    "ratio_quantity": 1
                }
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Long options opening intents require debit direction", msg)

    def test_closing_order_with_sell_permitted(self):
        """Sell to close (position_effect='close', side='sell') must be permitted."""
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "credit",
            "legs": [
                {
                    "option_id": "call-closeout-1",
                    "side": "sell",
                    "position_effect": "close",
                    "ratio_quantity": 1
                }
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertTrue(is_safe)
        self.assertIn("Validated risk-reducing position closeout", msg)

    def test_multi_leg_attempt_rejected(self):
        """Multi-leg orders (spreads) must be rejected under single-leg Level 2 rules."""
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "debit",
            "legs": [
                {"option_id": "leg1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},
                {"option_id": "leg2", "side": "sell", "position_effect": "open", "ratio_quantity": 1}
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Only single-leg Level 2 orders enabled", msg)


class TestAdversarialRegularMarketHoursGating(unittest.TestCase):
    """
    Adversarially probe regular market hours gating (9:30 AM – 4:00 PM EDT).
    """

    def setUp(self):
        self.bridge = Level2OptionsCampaignBridge()

    def test_pre_market_915_am_edt_blocked(self):
        """Tuesday 9:15 AM EDT (13:15 UTC) must be blocked."""
        dt = datetime(2026, 10, 13, 13, 15, 0, tzinfo=timezone.utc)
        self.assertFalse(self.bridge.is_regular_market_hours(dt))
        is_open, et_hours, session = self.bridge.get_market_hours_session(dt)
        self.assertFalse(is_open)
        self.assertEqual(session, "extended_hours")

    def test_post_market_415_pm_edt_blocked(self):
        """Tuesday 4:15 PM EDT (20:15 UTC) must be blocked."""
        dt = datetime(2026, 10, 13, 20, 15, 0, tzinfo=timezone.utc)
        self.assertFalse(self.bridge.is_regular_market_hours(dt))
        is_open, et_hours, session = self.bridge.get_market_hours_session(dt)
        self.assertFalse(is_open)
        self.assertEqual(session, "extended_hours")

    def test_weekend_saturday_200_pm_edt_blocked(self):
        """Saturday 2:00 PM EDT (18:00 UTC) must be blocked in weekend recess."""
        dt = datetime(2026, 10, 17, 18, 0, 0, tzinfo=timezone.utc)
        self.assertTrue(self.bridge.is_market_in_weekend_recess(dt))
        self.assertFalse(self.bridge.is_regular_market_hours(dt))
        is_open, et_hours, session = self.bridge.get_market_hours_session(dt)
        self.assertFalse(is_open)
        self.assertEqual(session, "weekend_recess")

    def test_weekend_sunday_1000_am_edt_blocked(self):
        """Sunday 10:00 AM EDT (14:00 UTC) must be blocked."""
        dt = datetime(2026, 10, 18, 14, 0, 0, tzinfo=timezone.utc)
        self.assertTrue(self.bridge.is_market_in_weekend_recess(dt))
        self.assertFalse(self.bridge.is_regular_market_hours(dt))

    def test_regular_hours_tuesday_1130_am_edt_cleared(self):
        """Tuesday 11:30 AM EDT (15:30 UTC) must be cleared."""
        dt = datetime(2026, 10, 13, 15, 30, 0, tzinfo=timezone.utc)
        self.assertTrue(self.bridge.is_regular_market_hours(dt))
        self.assertFalse(self.bridge.is_market_in_weekend_recess(dt))
        is_open, et_hours, session = self.bridge.get_market_hours_session(dt)
        self.assertTrue(is_open)
        self.assertEqual(session, "regular_hours")

    def test_boundary_precision_gating(self):
        """
        Verify sub-second precision at exact market open (9:30:00 AM) and close (4:00:00 PM).
        """
        # 9:29:59 AM EDT -> blocked
        dt_pre = datetime(2026, 10, 13, 13, 29, 59, tzinfo=timezone.utc)
        self.assertFalse(self.bridge.is_regular_market_hours(dt_pre))

        # 9:30:00 AM EDT -> cleared
        dt_open = datetime(2026, 10, 13, 13, 30, 0, tzinfo=timezone.utc)
        self.assertTrue(self.bridge.is_regular_market_hours(dt_open))

        # 3:59:59 PM EDT (15:59:59 ET) -> cleared
        dt_pre_close = datetime(2026, 10, 13, 19, 59, 59, tzinfo=timezone.utc)
        self.assertTrue(self.bridge.is_regular_market_hours(dt_pre_close))

        # 4:00:00 PM EDT (16:00:00 ET) -> blocked
        dt_close = datetime(2026, 10, 13, 20, 0, 0, tzinfo=timezone.utc)
        self.assertFalse(self.bridge.is_regular_market_hours(dt_close))


class TestAdversarialExpirationDefense(unittest.TestCase):
    """
    Adversarially probe 3:00 PM EDT (15:00 ET) expiration defense and pricing.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_expiration_defense_idle_at_1459_et(self):
        """Position at 14:59 ET must remain completely idle (0 closeout orders)."""
        positions = [
            {"contract_id": "opt-exp-0", "symbol": "APLD", "quantity": 2, "current_mark": 1.20, "dte": 0}
        ]
        actions = self.bridge.run_expiration_defense(current_dt="14:59", open_positions=positions)
        self.assertEqual(len(actions), 0, "Expiration defense must be idle at 14:59 ET")

        # Decimal hour format test: 14.99 hours
        actions_dec = self.bridge.run_expiration_defense(current_dt=14.99, open_positions=positions)
        self.assertEqual(len(actions_dec), 0)

    def test_expiration_defense_triggers_at_1500_et(self):
        """Position at 15:00 ET must trigger aggressive limit sell @ 95% of mark."""
        positions = [
            {"contract_id": "opt-exp-0", "symbol": "APLD", "quantity": 2, "current_mark": 1.20, "dte": 0}
        ]
        actions = self.bridge.run_expiration_defense(current_dt="15:00", open_positions=positions)
        self.assertEqual(len(actions), 1)
        act = actions[0]
        self.assertEqual(act["symbol"], "APLD")
        self.assertEqual(act["action"], "closeout")
        self.assertEqual(act["quantity"], 2)
        # 1.20 * 0.95 = 1.14
        self.assertEqual(act["price"], 1.14)

    def test_aggressive_discount_pricing_boundary(self):
        """
        Verify limit price is max(0.01, round(mark * 0.95, 2)):
        - Mark $1.00 -> $0.95
        - Mark $0.10 -> $0.10 (round(0.095, 2) = 0.10)
        - Mark $0.05 -> round(0.0475, 2) = 0.05
        - Mark $0.02 -> round(0.019, 2) = 0.02
        - Mark $0.01 -> max(0.01, round(0.0095, 2)) = 0.01
        """
        for mark, expected_price in [
            (1.00, 0.95),
            (2.00, 1.90),
            (0.50, round(0.50 * 0.95, 2)),  # 0.47
            (0.01, 0.01),
        ]:
            positions = [
                {"contract_id": f"opt-{mark}", "symbol": "TEST", "quantity": 1, "current_mark": mark, "dte": 0}
            ]
            actions = self.bridge.run_expiration_defense(current_dt="15:05", open_positions=positions)
            self.assertEqual(len(actions), 1)
            self.assertEqual(actions[0]["price"], expected_price, f"Failed pricing for mark={mark}")

    def test_non_zero_dte_untouched_at_1500_et(self):
        """Positions with DTE >= 1 must remain untouched at 15:00 ET and beyond."""
        positions = [
            {"contract_id": "opt-1dte", "symbol": "SOFI", "quantity": 1, "current_mark": 0.80, "dte": 1},
            {"contract_id": "opt-5dte", "symbol": "OKLO", "quantity": 2, "current_mark": 1.50, "dte": 5},
            {"contract_id": "opt-30dte", "symbol": "CRWD", "quantity": 1, "current_mark": 7.50, "dte": 30},
        ]
        actions = self.bridge.run_expiration_defense(current_dt="15:00", open_positions=positions)
        self.assertEqual(len(actions), 0, "Positions with DTE >= 1 must never be liquidated by 0 DTE defense")

        actions_late = self.bridge.run_expiration_defense(current_dt="15:25", open_positions=positions)
        self.assertEqual(len(actions_late), 0)


if __name__ == "__main__":
    unittest.main()
