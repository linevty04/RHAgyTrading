#!/usr/bin/env python3
"""
Custom Empirical Challenger Test Suite for Milestone 1 Iteration 3
Agent: challenger_m1_iter3_1

Adversarially tests:
1. Uppercase & mixed-case 'SELL', 'OPEN', 'CREDIT' collateral locking (100% cash backing).
2. Uppercase & mixed-case 'BUY', 'CLOSE' collateral release and cash restoration.
3. Wrong-side closing rejection:
   - 'sell to close' on a short put
   - 'buy to close' on a long put
   - closing non-existent positions
4. Balance consistency and cash/collateral conservation under all conditions.
5. Multi-leg credit spreads and mixed casing.
"""

import os
import sys
import unittest

CAMPAIGN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from rh_options_bridge import (
    RobinhoodOptionsBridge,
    OptionOrderPayload,
    OrderLeg,
    BridgeOrderValidationError,
    BridgeError,
)

class AdversarialChallenger1Tests(unittest.TestCase):
    def setUp(self):
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.bridge.reset_paper_account(initial_cash=2000.0)
        # Fetch standard SOFI contracts
        puts = self.bridge.get_instruments(symbol="SOFI", option_type="put", min_strike=9.0, max_strike=9.0)
        self.put_90 = puts[0]
        puts_85 = self.bridge.get_instruments(symbol="SOFI", option_type="put", min_strike=8.5, max_strike=8.5)
        self.put_85 = puts_85[0]
        calls_10 = self.bridge.get_instruments(symbol="SOFI", option_type="call", min_strike=10.0, max_strike=10.0)
        self.call_10 = calls_10[0]

    def tearDown(self):
        self.bridge.close()

    # -------------------------------------------------------------------------
    # 1. UPPERCASE & MIXED-CASE SELL / OPEN / CREDIT COLLATERAL LOCKING
    # -------------------------------------------------------------------------
    def test_uppercase_and_mixed_case_short_put_locks_100_percent_collateral(self):
        """
        Verify that uppercase 'SELL', 'OPEN' and mixed-case variants strictly lock 100%
        cash collateral ($900.00 for $9.00 strike put) and credit the option premium.
        """
        casing_variants = [
            ("SELL", "OPEN"),
            ("Sell", "Open"),
            ("sElL", "oPeN"),
            ("sell", "open"),
        ]
        for side, effect in casing_variants:
            with self.subTest(side=side, effect=effect):
                self.bridge.reset_paper_account(initial_cash=1000.0)
                leg = OrderLeg(self.put_90.contract_id, side, effect, 1)
                payload = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg], 1, 0.40, chain_symbol="SOFI")
                self.bridge.place_order(payload)

                port = self.bridge.get_portfolio()
                # 1 contract at strike 9.0 = $900.00 collateral locked
                self.assertEqual(port["collateral_locked"], 900.0, f"Collateral lock failed for {side}/{effect}")
                # Cash = 1000 - 900 + 40 = 140.0
                self.assertEqual(port["cash"], 140.0, f"Cash accounting failed for {side}/{effect}")
                self.assertEqual(port["buying_power"], 140.0)
                positions = self.bridge.get_positions()
                self.assertEqual(len(positions), 1)
                self.assertEqual(positions[0]["side"], "sell")

    def test_uppercase_credit_spread_locks_collateral(self):
        """
        Verify that uppercase 'CREDIT' direction on multi-leg spread locks collateral
        and credits premium properly.
        """
        for credit_casing in ["CREDIT", "Credit", "cReDiT", "credit"]:
            with self.subTest(direction=credit_casing):
                self.bridge.reset_paper_account(initial_cash=1000.0)
                leg_sell = OrderLeg(self.put_90.contract_id, "SELL", "OPEN", 1)
                leg_buy = OrderLeg(self.put_85.contract_id, "BUY", "OPEN", 1)
                payload = OptionOrderPayload(
                    "YOUR_RH_ACCOUNT_ID", [leg_sell, leg_buy], 1, 0.25, direction=credit_casing, chain_symbol="SOFI"
                )
                self.bridge.place_order(payload)
                port = self.bridge.get_portfolio()
                self.assertEqual(port["collateral_locked"], 900.0)
                self.assertEqual(port["cash"], 125.0)

    # -------------------------------------------------------------------------
    # 2. UPPERCASE & MIXED-CASE BUY / CLOSE COLLATERAL RELEASE & RESTORATION
    # -------------------------------------------------------------------------
    def test_uppercase_and_mixed_case_buy_close_releases_collateral(self):
        """
        Verify that uppercase 'BUY', 'CLOSE' releases locked collateral back to cash
        and nets out position to 0.
        """
        casing_variants = [
            ("BUY", "CLOSE"),
            ("Buy", "Close"),
            ("bUy", "cLoSe"),
            ("buy", "close"),
        ]
        for close_side, close_effect in casing_variants:
            with self.subTest(side=close_side, effect=close_effect):
                self.bridge.reset_paper_account(initial_cash=1000.0)
                # Open short put with uppercase
                leg_open = OrderLeg(self.put_90.contract_id, "SELL", "OPEN", 1)
                self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))
                self.assertEqual(self.bridge.get_portfolio()["collateral_locked"], 900.0)

                # Close with casing variant
                leg_close = OrderLeg(self.put_90.contract_id, close_side, close_effect, 1)
                self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.15, chain_symbol="SOFI"))

                port = self.bridge.get_portfolio()
                self.assertEqual(port["collateral_locked"], 0.0, f"Collateral not released for {close_side}/{close_effect}")
                # Cash = 140 + 900 - 15 = 1025.0
                self.assertEqual(port["cash"], 1025.0, f"Cash not restored for {close_side}/{close_effect}")
                self.assertEqual(len(self.bridge.get_positions()), 0)

    # -------------------------------------------------------------------------
    # 3. WRONG-SIDE CLOSING REJECTION
    # -------------------------------------------------------------------------
    def test_rejection_of_sell_to_close_on_short_put(self):
        """
        Verify rejection of 'sell to close' on an existing short put position.
        Must raise BridgeOrderValidationError and leave portfolio completely unaltered.
        """
        self.bridge.reset_paper_account(initial_cash=1000.0)
        leg_open = OrderLeg(self.put_90.contract_id, "SELL", "OPEN", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))

        # Attempt 'SELL' to 'CLOSE'
        leg_bad = OrderLeg(self.put_90.contract_id, "SELL", "CLOSE", 1)
        with self.assertRaises(BridgeOrderValidationError) as ctx:
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_bad], 1, 0.20, chain_symbol="SOFI"))
        self.assertIn("no matching opposing buy position found", str(ctx.exception))

        # Ledger state must be completely untouched
        port = self.bridge.get_portfolio()
        self.assertEqual(port["collateral_locked"], 900.0)
        self.assertEqual(port["cash"], 140.0)
        self.assertEqual(len(self.bridge.get_positions()), 1)

    def test_rejection_of_buy_to_close_on_long_put(self):
        """
        Verify rejection of 'buy to close' on an existing long put position.
        Must raise BridgeOrderValidationError and leave portfolio completely unaltered.
        """
        self.bridge.reset_paper_account(initial_cash=1000.0)
        # Open long put
        leg_open = OrderLeg(self.put_90.contract_id, "BUY", "OPEN", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.35, chain_symbol="SOFI"))

        port = self.bridge.get_portfolio()
        self.assertEqual(port["collateral_locked"], 0.0)
        self.assertEqual(port["cash"], 965.0)  # 1000 - 35
        self.assertEqual(len(self.bridge.get_positions()), 1)
        self.assertEqual(self.bridge.get_positions()[0]["side"], "buy")

        # Attempt 'BUY' to 'CLOSE'
        leg_bad = OrderLeg(self.put_90.contract_id, "BUY", "CLOSE", 1)
        with self.assertRaises(BridgeOrderValidationError) as ctx:
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_bad], 1, 0.50, chain_symbol="SOFI"))
        self.assertIn("no matching opposing sell position found", str(ctx.exception))

        # Ledger state must be completely untouched
        port = self.bridge.get_portfolio()
        self.assertEqual(port["collateral_locked"], 0.0)
        self.assertEqual(port["cash"], 965.0)
        self.assertEqual(len(self.bridge.get_positions()), 1)

    def test_rejection_of_closing_nonexistent_position(self):
        """
        Closing positions when none exist must raise BridgeOrderValidationError.
        """
        self.bridge.reset_paper_account(initial_cash=1000.0)
        for side in ["BUY", "SELL", "buy", "sell"]:
            with self.subTest(side=side):
                leg = OrderLeg(self.put_90.contract_id, side, "CLOSE", 1)
                with self.assertRaises(BridgeOrderValidationError):
                    self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg], 1, 0.25, chain_symbol="SOFI"))
        port = self.bridge.get_portfolio()
        self.assertEqual(port["collateral_locked"], 0.0)
        self.assertEqual(port["cash"], 1000.0)

    # -------------------------------------------------------------------------
    # 4. BALANCE CONSERVATION & INVARIANT CHECK UNDER ALL CONDITIONS
    # -------------------------------------------------------------------------
    def test_strict_balance_conservation_across_lifecycle(self):
        """
        Verify that under sequential opens, partial closes, and rejected orders:
        Cash + Collateral Locked matches exact trade ledger math at every single step.
        """
        self.bridge.reset_paper_account(initial_cash=3000.0)

        # Step 1: Open 3 contracts of $9.0 put ($2700 collateral, $120 premium)
        leg_open = OrderLeg(self.put_90.contract_id, "SELL", "OPEN", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 3, 0.40, chain_symbol="SOFI"))
        p = self.bridge.get_portfolio()
        self.assertEqual(p["collateral_locked"], 2700.0)
        self.assertEqual(p["cash"], 420.0)  # 3000 - 2700 + 120

        # Step 2: Attempt illegal actions (over-close, wrong-side close)
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order(OptionOrderPayload(
                "YOUR_RH_ACCOUNT_ID", [OrderLeg(self.put_90.contract_id, "BUY", "CLOSE", 1)], 4, 0.20, chain_symbol="SOFI"
            ))
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order(OptionOrderPayload(
                "YOUR_RH_ACCOUNT_ID", [OrderLeg(self.put_90.contract_id, "SELL", "CLOSE", 1)], 1, 0.20, chain_symbol="SOFI"
            ))
        # Balances must remain identical
        p = self.bridge.get_portfolio()
        self.assertEqual(p["collateral_locked"], 2700.0)
        self.assertEqual(p["cash"], 420.0)

        # Step 3: Partial close 1 contract at 0.20
        # Returns $900 collateral, debits $20
        self.bridge.place_order(OptionOrderPayload(
            "YOUR_RH_ACCOUNT_ID", [OrderLeg(self.put_90.contract_id, "BUY", "CLOSE", 1)], 1, 0.20, chain_symbol="SOFI"
        ))
        p = self.bridge.get_portfolio()
        self.assertEqual(p["collateral_locked"], 1800.0)
        self.assertEqual(p["cash"], 1300.0)  # 420 + 900 - 20

        # Step 4: Close remaining 2 contracts at 0.10
        # Returns $1800 collateral, debits $20
        self.bridge.place_order(OptionOrderPayload(
            "YOUR_RH_ACCOUNT_ID", [OrderLeg(self.put_90.contract_id, "BUY", "CLOSE", 1)], 2, 0.10, chain_symbol="SOFI"
        ))
        p = self.bridge.get_portfolio()
        self.assertEqual(p["collateral_locked"], 0.0)
        self.assertEqual(p["cash"], 3080.0)  # 1300 + 1800 - 20
        # Total profit: +$120 - $20 - $20 = +$80. Final cash = 3080.0.
        self.assertEqual(p["cash"], 3080.0)
        self.assertEqual(len(self.bridge.get_positions()), 0)

    def test_insufficient_cash_for_collateral_rejection(self):
        """Account with insufficient cash to lock 100% collateral is strictly rejected."""
        self.bridge.reset_paper_account(initial_cash=500.0)
        leg = OrderLeg(self.put_90.contract_id, "SELL", "OPEN", 1)
        with self.assertRaises(BridgeOrderValidationError) as ctx:
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg], 1, 0.40, chain_symbol="SOFI"))
        self.assertIn("Insufficient cash for collateral", str(ctx.exception))
        p = self.bridge.get_portfolio()
        self.assertEqual(p["cash"], 500.0)
        self.assertEqual(p["collateral_locked"], 0.0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
