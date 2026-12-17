#!/usr/bin/env python3
"""
Adversarial Stress & Exploitation Test Suite for rh_options_bridge.py
Executed by Challenger agent (challenger_m1_iter2_1).
Tests negative collateral attacks, parameter fuzzing, case normalization,
and PaperBroker position netting invariants.
"""

import os
import sys
import math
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

class AdversarialBridgeExploitTests(unittest.TestCase):
    def setUp(self):
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.bridge.reset_paper_account(initial_cash=1000.0)
        # Fetch valid SOFI put contract for testing
        contracts = self.bridge.get_instruments(symbol="SOFI", option_type="put", min_strike=9.0, max_strike=9.0)
        self.put_contract = contracts[0]
        call_contracts = self.bridge.get_instruments(symbol="SOFI", option_type="call", min_strike=10.0, max_strike=10.0)
        self.call_contract = call_contracts[0]

    def tearDown(self):
        self.bridge.close()

    # -----------------------------------------------------------------------
    # Suite A: Ratio Quantity Injections
    # -----------------------------------------------------------------------
    def test_negative_ratio_dataclass(self):
        for bad_ratio in [-1, -100, 0]:
            with self.subTest(ratio=bad_ratio):
                with self.assertRaises(BridgeOrderValidationError):
                    OrderLeg(self.put_contract.contract_id, "sell", "open", bad_ratio)

    def test_non_integer_ratio_dataclass(self):
        for bad_ratio in [1.5, 0.5, "1", None, [], {}, True, False]:
            with self.subTest(ratio=bad_ratio):
                with self.assertRaises(BridgeOrderValidationError):
                    OrderLeg(self.put_contract.contract_id, "sell", "open", bad_ratio)

    def test_negative_ratio_dict_injection(self):
        for bad_ratio in [-1, 0, -10]:
            with self.subTest(ratio=bad_ratio):
                with self.assertRaises((BridgeOrderValidationError, ValueError)):
                    self.bridge.place_order({
                        "account_number": "YOUR_RH_ACCOUNT_ID",
                        "legs": [{
                            "option_id": self.put_contract.contract_id,
                            "side": "sell",
                            "position_effect": "open",
                            "ratio_quantity": bad_ratio
                        }],
                        "quantity": 1,
                        "price": 0.40
                    })
                port = self.bridge.get_portfolio()
                self.assertEqual(port["cash"], 1000.0)
                self.assertEqual(port["collateral_locked"], 0.0)

    # -----------------------------------------------------------------------
    # Suite B: Invalid Parameters & Casing Fuzzing
    # -----------------------------------------------------------------------
    def test_invalid_side(self):
        for bad_side in ["invalid", "hold", "neutral", "", 123, None]:
            with self.subTest(side=bad_side):
                with self.assertRaises((BridgeOrderValidationError, ValueError)):
                    OrderLeg(self.put_contract.contract_id, bad_side, "open", 1)

    def test_invalid_position_effect(self):
        for bad_effect in ["liquidate", "exercise", "hold", "", 123, None]:
            with self.subTest(effect=bad_effect):
                with self.assertRaises((BridgeOrderValidationError, ValueError)):
                    OrderLeg(self.put_contract.contract_id, "sell", bad_effect, 1)

    def test_invalid_direction_multileg(self):
        leg1 = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        leg2 = OrderLeg(self.call_contract.contract_id, "buy", "open", 1)
        for bad_dir in ["invalid", None, "", 123]:
            with self.subTest(direction=bad_dir):
                p = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.50, direction=bad_dir)
                with self.assertRaises(BridgeOrderValidationError):
                    p.validate()

    def test_in_place_mutation_validation(self):
        leg = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        with self.assertRaises(BridgeOrderValidationError):
            leg["ratio_quantity"] = -1
        with self.assertRaises(BridgeOrderValidationError):
            leg["side"] = "invalid"
        with self.assertRaises(BridgeOrderValidationError):
            leg["position_effect"] = "invalid"

    # -----------------------------------------------------------------------
    # Suite C: Case Normalization & Collateral Bypass Challenge
    # -----------------------------------------------------------------------
    def test_uppercase_sell_open_collateral_bypass(self):
        """
        Adversarial test: Submitting uppercase 'SELL' and 'OPEN'.
        Must NOT bypass collateral locks. Collateral must be locked at $900.00.
        """
        leg = OrderLeg(self.put_contract.contract_id, "SELL", "OPEN", 1)
        payload = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg], 1, 0.40, chain_symbol="SOFI")
        res = self.bridge.place_order(payload)
        port = self.bridge.get_portfolio()
        # If uppercase bypasses collateral, collateral_locked is 0.0 and cash is 960.0
        self.assertEqual(port["collateral_locked"], 900.0, "EXPLOIT FOUND: Uppercase SELL/OPEN bypassed collateral lock!")
        self.assertEqual(port["cash"], 140.0, "EXPLOIT FOUND: Cash accounting failed on uppercase SELL/OPEN!")

    def test_uppercase_buy_close_collateral_release(self):
        """
        Adversarial test: Submitting uppercase 'BUY' and 'CLOSE' on existing CSP.
        Must release collateral and net position to 0.
        """
        # Open regular CSP
        leg_open = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))
        self.assertEqual(self.bridge.get_portfolio()["collateral_locked"], 900.0)

        # Close with uppercase BUY and CLOSE
        leg_close = OrderLeg(self.put_contract.contract_id, "BUY", "CLOSE", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI"))
        port = self.bridge.get_portfolio()
        positions = self.bridge.get_positions()
        self.assertEqual(port["collateral_locked"], 0.0, "EXPLOIT FOUND: Uppercase BUY/CLOSE failed to unlock collateral!")
        self.assertEqual(port["cash"], 1020.0, "EXPLOIT FOUND: Cash not credited with unlocked collateral on uppercase BUY/CLOSE!")
        self.assertEqual(len(positions), 0, "EXPLOIT FOUND: Position not netted to 0 on uppercase BUY/CLOSE!")

    def test_uppercase_credit_direction_spread(self):
        """
        Adversarial test: Submitting uppercase 'CREDIT' direction on multi-leg spread.
        Must lock required collateral and credit premium.
        """
        leg1 = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        contracts_85 = self.bridge.get_instruments(symbol="SOFI", option_type="put", min_strike=8.5, max_strike=8.5)
        leg2 = OrderLeg(contracts_85[0].contract_id, "buy", "open", 1)
        payload = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.20, direction="CREDIT", chain_symbol="SOFI")
        res = self.bridge.place_order(payload)
        port = self.bridge.get_portfolio()
        self.assertEqual(port["collateral_locked"], 900.0, "EXPLOIT FOUND: Uppercase CREDIT direction failed to lock collateral!")
        self.assertEqual(port["cash"], 120.0, "EXPLOIT FOUND: Uppercase CREDIT direction debited cash instead of crediting!")

    # -----------------------------------------------------------------------
    # Suite D: PaperBroker Position Netting & Lifecycle Invariants
    # -----------------------------------------------------------------------
    def test_csp_lifecycle_full_open_and_close(self):
        # Open CSP
        leg_open = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))
        p1 = self.bridge.get_portfolio()
        pos1 = self.bridge.get_positions()
        self.assertEqual(p1["collateral_locked"], 900.0)
        self.assertEqual(p1["cash"], 140.0)
        self.assertEqual(len(pos1), 1)
        self.assertEqual(pos1[0]["quantity"], 1)

        # Close CSP
        leg_close = OrderLeg(self.put_contract.contract_id, "buy", "close", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI"))
        p2 = self.bridge.get_portfolio()
        pos2 = self.bridge.get_positions()
        self.assertEqual(p2["collateral_locked"], 0.0)
        self.assertEqual(p2["cash"], 1020.0)
        self.assertEqual(len(pos2), 0)

    def test_csp_lifecycle_partial_closes(self):
        self.bridge.reset_paper_account(initial_cash=3000.0)
        leg_open = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        # Open 3 contracts ($2700 collateral, $120 premium)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 3, 0.40, chain_symbol="SOFI"))
        p = self.bridge.get_portfolio()
        self.assertEqual(p["collateral_locked"], 2700.0)
        self.assertEqual(p["cash"], 420.0)

        # Close 1 contract ($900 collateral returned, $20 debit)
        leg_close = OrderLeg(self.put_contract.contract_id, "buy", "close", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI"))
        p = self.bridge.get_portfolio()
        pos = self.bridge.get_positions()
        self.assertEqual(p["collateral_locked"], 1800.0)
        self.assertEqual(p["cash"], 1300.0)
        self.assertEqual(len(pos), 1)
        self.assertEqual(pos[0]["quantity"], 2)

        # Close remaining 2 contracts ($1800 collateral returned, $40 debit)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 2, 0.20, chain_symbol="SOFI"))
        p = self.bridge.get_portfolio()
        pos = self.bridge.get_positions()
        self.assertEqual(p["collateral_locked"], 0.0)
        self.assertEqual(p["cash"], 3060.0)
        self.assertEqual(len(pos), 0)

    def test_over_close_rejection(self):
        leg_open = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))
        leg_close = OrderLeg(self.put_contract.contract_id, "buy", "close", 1)
        # Attempt to close 2 contracts when only 1 is open
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 2, 0.20, chain_symbol="SOFI"))
        p = self.bridge.get_portfolio()
        self.assertEqual(p["collateral_locked"], 900.0)
        self.assertEqual(p["cash"], 140.0)

    def test_close_nonexistent_position_rejection(self):
        leg_close = OrderLeg(self.put_contract.contract_id, "buy", "close", 1)
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI"))

    def test_wrong_side_close_rejection(self):
        # Open short put (side='sell')
        leg_open = OrderLeg(self.put_contract.contract_id, "sell", "open", 1)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))
        # Attempt to close with side='sell', position_effect='close' (opposing side mismatch)
        leg_bad_close = OrderLeg(self.put_contract.contract_id, "sell", "close", 1)
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_bad_close], 1, 0.20, chain_symbol="SOFI"))

if __name__ == "__main__":
    unittest.main(verbosity=2)
