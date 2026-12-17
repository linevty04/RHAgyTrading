"""
Empirical Adversarial Stress Test Suite for Milestone 2:
Dual-Ready Strategy Constructors, Naked Call Shield & Gating (Features F9-F12).

Attacks and stress-tests:
1. Naked Call Shield Stress: Single-leg short calls, disguised ratio short calls,
   covered calls with 0 shares, 99 shares, deficits, strike < cost basis.
2. Cash-Secured Put Stress: Collateral cap ($1,200), cash equality boundary, cash deficit.
3. Level 3 Auto-Gating: Multi-leg structures on option_level_2 vs option_level_3.
4. Vertical Spread Invariant: Mathematically invalid combinations of max_loss + max_profit vs width*100*qty.
5. Quarantined Crypto Isolation: Prohibited account YOUR_CRYPTO_ACCOUNT_ID and crypto symbols.
6. Schema Conformance: Complete absence of chain_symbol and underlying_type in ExecutionService.payload.
"""

import os
import sys
from datetime import datetime, timezone
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from trading_control.option_strategies import (
    build_option_order_intent,
    snap_option_price,
    NakedCallViolationError,
    QUARANTINED_CRYPTO_ACCOUNT
)
from trading_control.execution import ExecutionService
from trading_control.risk import RiskManager
from trading_control.types import OrderIntent


class TestNakedCallShieldStress(unittest.TestCase):
    """
    Stress-test the Naked Call Shield across all tiers and entry vectors.
    Robinhood Limited Margin Account YOUR_RH_ACCOUNT_ID prohibits naked short options.
    """

    def setUp(self):
        self.l2_account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "option_level": "option_level_2",
            "equity": 3474.0,
            "buying_power": 3474.0,
            "cash": 1300.0,
            "positions": {"AAPL": {"quantity": 100.0, "cost_basis": 220.0}},
            "complete": True,
            "observed_at": datetime.now(timezone.utc).isoformat()
        }
        self.l3_account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "option_level": "option_level_3",
            "equity": 3474.0,
            "buying_power": 3474.0,
            "cash": 1300.0,
            "positions": {"AAPL": {"quantity": 100.0, "cost_basis": 220.0}},
            "complete": True,
            "observed_at": datetime.now(timezone.utc).isoformat()
        }
        self.config = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "mode": "manage",
            "cash_reserve_fraction": 0.3,
            "quote_max_age_seconds": 60,
            "account_max_age_seconds": 60
        }
        self.ledger = MagicMock()
        self.ledger.get.return_value = None
        self.ledger.unresolved.return_value = False
        self.ledger.pending.return_value = []
        self.ledger.model.return_value = {"status": "production"}
        self.risk_manager = RiskManager(self.config, self.ledger)

    def test_explicit_naked_short_call_blocked_all_tiers(self):
        """Stress: NakedShortCall constructor must raise NakedCallViolationError unconditionally."""
        cand = {"symbol": "NVDA", "strike": 150.0, "option_id": "c_nvda_150"}
        for tier in ("option_level_1", "option_level_2", "option_level_3", "institutional"):
            acct = dict(self.l2_account, option_level=tier)
            with self.assertRaises(NakedCallViolationError, msg=f"Failed to raise on tier {tier}"):
                build_option_order_intent("NakedShortCall", cand, acct, self.config)

    def test_covered_call_with_zero_shares_raises_naked_call_violation(self):
        """Stress: CoveredCall on symbol with 0 shares held must raise NakedCallViolationError."""
        cand = {
            "symbol": "MSFT",  # 0 shares in account
            "option_id": "c_msft_450",
            "strike": 450.0,
            "cost_basis": 400.0,
            "limit_price": 2.50,
            "quantity": 1
        }
        with self.assertRaises(NakedCallViolationError):
            build_option_order_intent("CoveredCall", cand, self.l2_account, self.config)

    def test_covered_call_with_99_shares_raises_naked_call_violation(self):
        """Stress: CoveredCall with 99 shares (1 short of 100) must raise NakedCallViolationError."""
        acct = dict(self.l2_account, positions={"AAPL": {"quantity": 99.0, "cost_basis": 200.0}})
        cand = {
            "symbol": "AAPL",
            "option_id": "c_aapl_250",
            "strike": 250.0,
            "cost_basis": 200.0,
            "limit_price": 1.50,
            "quantity": 1
        }
        with self.assertRaises(NakedCallViolationError):
            build_option_order_intent("CoveredCall", cand, acct, self.config)

    def test_covered_call_with_uncommitted_share_deficits(self):
        """Stress: Selling 2 or more contracts with partial coverage (e.g. 150 shares for 2 contracts)."""
        acct = dict(self.l2_account, positions={"AAPL": {"quantity": 199.9, "cost_basis": 200.0}})
        cand = {
            "symbol": "AAPL",
            "option_id": "c_aapl_250",
            "strike": 250.0,
            "cost_basis": 200.0,
            "limit_price": 1.50,
            "quantity": 2  # Needs 200 shares, only has 199.9
        }
        with self.assertRaises(NakedCallViolationError):
            build_option_order_intent("CoveredCall", cand, acct, self.config)

    def test_covered_call_strike_below_cost_basis_blocked(self):
        """Stress: Strike < cost basis must be blocked (guaranteed capital loss violation)."""
        cand = {
            "symbol": "AAPL",
            "option_id": "c_aapl_200",
            "strike": 200.0,
            "cost_basis": 220.0,  # Strike is below cost basis
            "limit_price": 2.00,
            "quantity": 1
        }
        with self.assertRaises((ValueError, NakedCallViolationError)):
            build_option_order_intent("CoveredCall", cand, self.l2_account, self.config)

    def test_covered_call_strike_below_cost_basis_raises_naked_call_violation_strictly(self):
        """
        Challenge Mission: Confirm NakedCallViolationError is raised in 100% of uncovered/impaired short call cases,
        including covered calls with strike < cost basis.
        """
        cand = {
            "symbol": "AAPL",
            "option_id": "c_aapl_200",
            "strike": 200.0,
            "cost_basis": 220.0,
            "limit_price": 2.00,
            "quantity": 1
        }
        with self.assertRaises(NakedCallViolationError, msg="Expected NakedCallViolationError on strike < cost basis"):
            build_option_order_intent("CoveredCall", cand, self.l2_account, self.config)

    def test_risk_manager_evaluates_single_leg_short_call_raises_naked_call_violation(self):
        """Stress: Direct submission of an unhedged short call intent to RiskManager must raise NakedCallViolationError."""
        now = datetime.now(timezone.utc)
        short_call_intent = OrderIntent(
            ref_id="disguised_naked_call_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="sell",
            quantity=1,
            limit_price=3.50,
            effect="open",
            strategy_id="custom_alpha_short_call",
            planned_loss=350.0,
            maximum_loss=350.0,
            legs=({"option_id": "c_spy_600", "side": "sell", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},),
            direction="credit",
            quote={
                "symbol": "SPY",
                "instrument_id": "c_spy_600",
                "option_type": "call",
                "source": "robinhood",
                "synthetic": False,
                "bid": 3.45,
                "ask": 3.50,
                "observed_at": now.isoformat(),
                "received_at": now.isoformat()
            }
        )
        with self.assertRaises(NakedCallViolationError):
            self.risk_manager.evaluate(short_call_intent, self.l2_account, now=now)

    def test_risk_manager_covered_call_without_shares_raises_naked_call_violation(self):
        """Stress: Intent claims strategy_id='l2_covered_call' but account has 0 shares."""
        now = datetime.now(timezone.utc)
        empty_acct = dict(self.l2_account, positions={})
        cc_intent = OrderIntent(
            ref_id="fake_covered_call",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="AAPL",
            side="sell",
            quantity=1,
            limit_price=1.50,
            effect="open",
            strategy_id="l2_covered_call",
            planned_loss=0.0,
            maximum_loss=0.0,
            legs=({"option_id": "c_aapl_250", "side": "sell", "position_effect": "open", "ratio_quantity": 1},),
            direction="credit",
            quote={
                "symbol": "AAPL",
                "instrument_id": "c_aapl_250",
                "source": "robinhood",
                "synthetic": False,
                "bid": 1.45,
                "ask": 1.50,
                "observed_at": now.isoformat(),
                "received_at": now.isoformat()
            }
        )
        with self.assertRaises(NakedCallViolationError):
            self.risk_manager.evaluate(cc_intent, empty_acct, now=now)

    def test_ratio_short_call_disguised_as_spread_must_not_pass_as_safe(self):
        """
        Adversarial Challenge: Disguising a ratio short call (1 long call, 2 short calls)
        inside a multi-leg spread structure.
        Selling 2 calls against 1 long call leaves 1 call naked (unlimited upside risk).
        """
        cand_ratio = {
            "symbol": "SPY",
            "k_long": 590.0,
            "k_short": 595.0,
            "limit_price": 1.50,
            "direction": "credit",
            "max_loss": 350.0,
            "max_profit": 150.0,
            "legs": (
                {"option_id": "c_spy_590", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},
                {"option_id": "c_spy_595", "side": "sell", "position_effect": "open", "ratio_quantity": 2, "option_type": "call"}
            )
        }
        # In build_option_order_intent:
        # A 1:2 ratio spread is NOT a vertical debit/credit spread.
        # If passed as 'RatioShortCall' or unknown constructor, must raise ValueError
        with self.assertRaises(ValueError):
            build_option_order_intent("RatioShortCall", cand_ratio, self.l3_account, self.config)

    def test_ratio_short_call_disguised_in_vertical_debit_spread_constructor(self):
        """
        Adversarial Challenge: An attacker names strategy_type='VerticalDebitSpread'
        but passes a 1:2 ratio call spread (1 buy call, 2 sell calls).
        Under the Naked Call Shield, any uncovered short call MUST raise NakedCallViolationError.
        """
        cand_ratio = {
            "symbol": "SPY",
            "k_long": 590.0,
            "k_short": 595.0,
            "limit_price": 2.00,
            "direction": "debit",
            "max_loss": 200.0,
            "max_profit": 300.0,
            "legs": (
                {"option_id": "c_spy_590", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},
                {"option_id": "c_spy_595", "side": "sell", "position_effect": "open", "ratio_quantity": 2, "option_type": "call"}
            )
        }
        with self.assertRaises(NakedCallViolationError, msg="Naked Call Shield failed: Ratio short call disguised in VerticalDebitSpread did not raise NakedCallViolationError"):
            build_option_order_intent("VerticalDebitSpread", cand_ratio, self.l3_account, self.config)

    def test_multi_leg_uncovered_short_call_disguised_in_risk_manager(self):
        """
        Adversarial Challenge: An OrderIntent with multiple legs containing an unhedged
        short call (e.g. 1 short call + 1 long put, with 0 shares of stock) is submitted
        to RiskManager.evaluate on option_level_3.
        Must raise NakedCallViolationError or reject, NEVER return allowed=True.
        """
        now = datetime.now(timezone.utc)
        disguised_collar = OrderIntent(
            ref_id="disguised_collar_eval",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="sell",
            quantity=1,
            limit_price=2.0,
            effect="open",
            strategy_id="l3_collar_disguise",
            model_version="production_v1",
            theme="unclassified",
            planned_loss=200.0,
            maximum_loss=200.0,
            expected_net_profit=100.0,
            stop_price=0.0,
            generated_at=now.isoformat(),
            expires_at="2099-01-01T00:00:00+00:00",
            legs=(
                {"option_id": "c1", "side": "sell", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},
                {"option_id": "p1", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "option_type": "put"}
            ),
            direction="credit",
            quote={"symbol": "SPY", "source": "robinhood", "synthetic": False, "bid": 1.95, "ask": 2.0, "observed_at": now.isoformat(), "received_at": now.isoformat()}
        )
        with self.assertRaises(NakedCallViolationError, msg="Naked Call Shield failed: Disguised multi-leg uncovered short call did not raise NakedCallViolationError"):
            self.risk_manager.evaluate(disguised_collar, self.l3_account, now=now)


class TestCashSecuredPutStress(unittest.TestCase):
    """
    Stress-test Cash-Secured Put (CSP) constraints:
    - 100% cash collateral requirement
    - $1,200 single-slot collateral cap on Account YOUR_RH_ACCOUNT_ID
    - Strict boundary behavior (equal, deficit by 1 cent, zero cash)
    """

    def setUp(self):
        self.account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "option_level": "option_level_2",
            "equity": 3474.0,
            "buying_power": 3474.0,
            "cash": 1200.0,
            "positions": {},
            "complete": True,
            "observed_at": datetime.now(timezone.utc).isoformat()
        }
        self.config = {"account_number": "YOUR_RH_ACCOUNT_ID"}

    def test_csp_strike_exceeds_1200_cap(self):
        """Stress: Strike * 100 > $1,200 single-slot collateral cap must be rejected even with ample cash."""
        acct_plenty_cash = dict(self.account, cash=25000.0)
        # Strike $12.01 -> collateral $1,201.00 > $1,200.00
        cand_over = {"symbol": "SOFI", "option_id": "p_sofi_1201", "strike": 12.01, "limit_price": 0.50, "quantity": 1}
        with self.assertRaises(ValueError) as cm:
            build_option_order_intent("CashSecuredPut", cand_over, acct_plenty_cash, self.config)
        self.assertIn("exceeds $1,200 single-slot collateral cap", str(cm.exception))

        # Strike $140 (NVDA) -> collateral $14,000 >> $1,200
        cand_huge = {"symbol": "NVDA", "option_id": "p_nvda_140", "strike": 140.0, "limit_price": 3.00, "quantity": 1}
        with self.assertRaises(ValueError) as cm2:
            build_option_order_intent("CashSecuredPut", cand_huge, acct_plenty_cash, self.config)
        self.assertIn("exceeds $1,200 single-slot collateral cap", str(cm2.exception))

    def test_csp_cash_exactly_equal_to_collateral(self):
        """Boundary: Cash exactly equals required collateral ($1,000.00 cash for $10 strike)."""
        acct_exact = dict(self.account, cash=1000.0)
        cand = {"symbol": "SOFI", "option_id": "p_sofi_10", "strike": 10.0, "limit_price": 0.40, "quantity": 1}
        intent = build_option_order_intent("CashSecuredPut", cand, acct_exact, self.config)
        self.assertEqual(intent.planned_loss, 1000.0)
        self.assertEqual(intent.side, "sell")
        self.assertEqual(intent.direction, "credit")

    def test_csp_cash_one_cent_below_collateral(self):
        """Boundary: Cash is $999.99 for $1,000.00 required collateral -> must raise ValueError."""
        acct_short = dict(self.account, cash=999.99)
        cand = {"symbol": "SOFI", "option_id": "p_sofi_10", "strike": 10.0, "limit_price": 0.40, "quantity": 1}
        with self.assertRaises(ValueError) as cm:
            build_option_order_intent("CashSecuredPut", cand, acct_short, self.config)
        self.assertIn("Insufficient cash collateral", str(cm.exception))

    def test_csp_zero_or_negative_cash(self):
        """Stress: Cash is 0.0 or negative -> must raise ValueError."""
        for bad_cash in (0.0, -150.0):
            acct_bad = dict(self.account, cash=bad_cash)
            cand = {"symbol": "SOFI", "option_id": "p_sofi_10", "strike": 10.0, "limit_price": 0.40, "quantity": 1}
            with self.assertRaises(ValueError):
                build_option_order_intent("CashSecuredPut", cand, acct_bad, self.config)

    def test_csp_collateral_cap_boundary_exactly_1200(self):
        """Boundary: Strike $12.00 requires exactly $1,200.00 collateral and must pass when cash >= 1200."""
        cand_12 = {"symbol": "F", "option_id": "p_f_12", "strike": 12.00, "limit_price": 0.35, "quantity": 1}
        intent = build_option_order_intent("CashSecuredPut", cand_12, self.account, self.config)
        self.assertEqual(intent.planned_loss, 1200.0)


class TestLevel3AutoGatingStress(unittest.TestCase):
    """
    Stress-test Level 3 Multi-Leg Auto-Gating.
    Account YOUR_RH_ACCOUNT_ID is currently option_level_2.
    Multi-leg structures MUST raise PermissionError on option_level_2 and
    auto-activate cleanly without code modification on option_level_3.
    """

    def setUp(self):
        self.l2_account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "option_level": "option_level_2",
            "cash": 2000.0
        }
        self.l3_account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "option_level": "option_level_3",
            "cash": 2000.0
        }
        self.config = {"account_number": "YOUR_RH_ACCOUNT_ID"}

        self.l3_strategies = [
            ("VerticalDebitSpread", {
                "symbol": "SPY", "k_long": 590.0, "k_short": 595.0, "limit_price": 2.10,
                "direction": "debit", "max_loss": 210.0, "max_profit": 290.0,
                "legs": (
                    {"option_id": "c_590", "side": "buy", "position_effect": "open", "ratio_quantity": 1},
                    {"option_id": "c_595", "side": "sell", "position_effect": "open", "ratio_quantity": 1}
                )
            }),
            ("VerticalCreditSpread", {
                "symbol": "IWM", "k_short": 220.0, "k_long": 215.0, "limit_price": 1.40,
                "direction": "credit", "max_loss": 360.0, "max_profit": 140.0,
                "legs": (
                    {"option_id": "p_220", "side": "sell", "position_effect": "open", "ratio_quantity": 1},
                    {"option_id": "p_215", "side": "buy", "position_effect": "open", "ratio_quantity": 1}
                )
            }),
            ("PreCatalystCalendar", {
                "symbol": "QQQ", "k_long": 500.0, "k_short": 500.0, "limit_price": 1.75,
                "direction": "debit", "max_loss": 175.0, "max_profit": 325.0,
                "legs": (
                    {"option_id": "c_near", "side": "sell", "position_effect": "open", "ratio_quantity": 1},
                    {"option_id": "c_far", "side": "buy", "position_effect": "open", "ratio_quantity": 1}
                )
            }),
            ("SyntheticPDTGainLock", {
                "symbol": "QQQ", "k_long": 500.0, "k_short": 505.0, "limit_price": 1.95,
                "direction": "credit", "max_loss": 305.0, "max_profit": 195.0,
                "legs": (
                    {"option_id": "p_qqq_short", "side": "sell", "position_effect": "open", "ratio_quantity": 1},
                )
            }),
            ("AtomicRoll", {
                "symbol": "SPY", "limit_price": 0.45, "direction": "debit", "quantity": 1,
                "legs": (
                    {"option_id": "c_old", "side": "sell", "position_effect": "close", "ratio_quantity": 1},
                    {"option_id": "c_new", "side": "buy", "position_effect": "open", "ratio_quantity": 1}
                )
            }),
        ]

    def test_all_l3_structures_blocked_on_level_2(self):
        """Stress: All 5 Level-3 strategies MUST raise PermissionError when account is option_level_2."""
        for strat_name, cand in self.l3_strategies:
            with self.subTest(strategy=strat_name):
                with self.assertRaises(PermissionError, msg=f"{strat_name} did not raise PermissionError on L2"):
                    build_option_order_intent(strat_name, cand, self.l2_account, self.config)

    def test_all_l3_structures_succeed_on_level_3(self):
        """Stress: All 5 Level-3 strategies MUST cleanly construct OrderIntent on option_level_3."""
        for strat_name, cand in self.l3_strategies:
            with self.subTest(strategy=strat_name):
                intent = build_option_order_intent(strat_name, cand, self.l3_account, self.config)
                self.assertIsInstance(intent, OrderIntent)
                self.assertEqual(intent.asset, "option")
                self.assertTrue(len(intent.legs) >= 1)

    def test_invalid_unapproved_tiers_blocked(self):
        """Stress: Accounts with None, 'unapproved', or 'option_level_1' must raise PermissionError."""
        strat_name, cand = self.l3_strategies[0]
        for bad_tier in (None, "unapproved", "option_level_1", "tier_unknown"):
            acct = {"account_number": "YOUR_RH_ACCOUNT_ID", "option_level": bad_tier}
            with self.assertRaises(PermissionError):
                build_option_order_intent(strat_name, cand, acct, self.config)


class TestVerticalSpreadInvariantStress(unittest.TestCase):
    """
    Stress-test the defined-risk vertical spread invariant:
    abs((max_profit + max_loss) - (width * 100 * qty)) <= 1e-4
    Must strictly reject broken or non-zero-sum payoff profiles.
    """

    def setUp(self):
        self.account = {"account_number": "YOUR_RH_ACCOUNT_ID", "option_level": "option_level_3"}
        self.config = {"account_number": "YOUR_RH_ACCOUNT_ID"}

    def test_spread_invariant_valid_cases(self):
        """Verify compliant vertical debit and credit spreads pass invariant verification."""
        # 5-wide debit spread, qty 1: width=5, total=500. loss=210, profit=290
        cand_debit = {
            "symbol": "SPY", "k_long": 590.0, "k_short": 595.0, "limit_price": 2.10,
            "direction": "debit", "max_loss": 210.0, "max_profit": 290.0, "quantity": 1,
            "legs": ({}, {})
        }
        intent_d = build_option_order_intent("VerticalDebitSpread", cand_debit, self.account, self.config)
        self.assertAlmostEqual(intent_d.planned_loss + intent_d.expected_net_profit, 500.0)

        # 10-wide credit spread, qty 2: width=10, total=2000. loss=1400, profit=600
        cand_credit = {
            "symbol": "QQQ", "k_short": 500.0, "k_long": 490.0, "limit_price": 3.00,
            "direction": "credit", "max_loss": 1400.0, "max_profit": 600.0, "quantity": 2,
            "legs": ({}, {})
        }
        intent_c = build_option_order_intent("VerticalCreditSpread", cand_credit, self.account, self.config)
        self.assertAlmostEqual(intent_c.planned_loss + intent_c.expected_net_profit, 2000.0)

    def test_spread_invariant_violation_undershoot(self):
        """Stress: MaxProfit + MaxLoss < Width * 100 * qty -> must raise ValueError."""
        # Width = 5.0, qty = 1 -> target 500.0. Given: loss=200, profit=295 (sum=495 != 500)
        cand_under = {
            "symbol": "SPY", "k_long": 590.0, "k_short": 595.0, "limit_price": 2.00,
            "direction": "debit", "max_loss": 200.0, "max_profit": 295.0, "quantity": 1,
            "legs": ({}, {})
        }
        with self.assertRaises(ValueError) as cm:
            build_option_order_intent("VerticalDebitSpread", cand_under, self.account, self.config)
        self.assertIn("Spread Invariant Violation", str(cm.exception))

    def test_spread_invariant_violation_overshoot(self):
        """Stress: MaxProfit + MaxLoss > Width * 100 * qty -> must raise ValueError."""
        # Width = 5.0, qty = 1 -> target 500.0. Given: loss=200, profit=305 (sum=505 != 500)
        cand_over = {
            "symbol": "SPY", "k_long": 590.0, "k_short": 595.0, "limit_price": 2.00,
            "direction": "debit", "max_loss": 200.0, "max_profit": 305.0, "quantity": 1,
            "legs": ({}, {})
        }
        with self.assertRaises(ValueError) as cm:
            build_option_order_intent("VerticalDebitSpread", cand_over, self.account, self.config)
        self.assertIn("Spread Invariant Violation", str(cm.exception))

    def test_spread_invariant_multi_contract_quantity_scaling(self):
        """Stress: Forgetting to multiply width * 100 by quantity must fail invariant."""
        # Width = 5.0, qty = 3 -> target 1500.0. Candidate specifies unscaled 500.0 sum
        cand_unscaled = {
            "symbol": "SPY", "k_long": 590.0, "k_short": 595.0, "limit_price": 2.00,
            "direction": "debit", "max_loss": 200.0, "max_profit": 300.0, "quantity": 3,
            "legs": ({}, {})
        }
        with self.assertRaises(ValueError) as cm:
            build_option_order_intent("VerticalDebitSpread", cand_unscaled, self.account, self.config)
        self.assertIn("Spread Invariant Violation", str(cm.exception))


class TestQuarantinedCryptoIsolationStress(unittest.TestCase):
    """
    Stress-test the immutable quarantine on Crypto Account YOUR_CRYPTO_ACCOUNT_ID and all crypto tickers.
    No option order intent may target crypto accounts or crypto underlyings under any condition.
    """

    def setUp(self):
        self.config = {"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "live"}
        self.crypto_tickers = ["BTC", "ETH", "SOL", "DOGE", "BTC-USD", "ETH/USDT", "DOGEUSD"]

    def test_quarantined_account_number_raises_value_error(self):
        """Stress: Any attempt to build an intent on account YOUR_CRYPTO_ACCOUNT_ID raises ValueError."""
        bad_acct = {
            "account_number": QUARANTINED_CRYPTO_ACCOUNT,
            "option_level": "option_level_3",
            "cash": 10000.0
        }
        cand = {"symbol": "SPY", "option_id": "c_spy", "strike": 590.0, "limit_price": 2.0, "quantity": 1}
        for strat in ("LongCall", "LongPut", "CashSecuredPut", "NakedShortCall", "VerticalDebitSpread"):
            with self.subTest(strategy=strat):
                with self.assertRaises(ValueError, msg=f"Account quarantine failed for {strat}"):
                    build_option_order_intent(strat, cand, bad_acct, self.config)

    def test_crypto_symbols_raise_value_error(self):
        """Stress: All known crypto symbols raise ValueError unconditionally across constructors."""
        valid_acct = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "option_level": "option_level_2",
            "cash": 5000.0
        }
        for ticker in self.crypto_tickers:
            with self.subTest(symbol=ticker):
                cand = {"symbol": ticker, "option_id": f"c_{ticker}", "strike": 100.0, "limit_price": 1.0, "quantity": 1}
                with self.assertRaises(ValueError, msg=f"Failed to isolate crypto symbol {ticker}"):
                    build_option_order_intent("LongCall", cand, valid_acct, self.config)

    def test_risk_manager_isolates_quarantined_crypto(self):
        """Stress: RiskManager.evaluate rejects intents targeting quarantined account or crypto symbol."""
        now = datetime.now(timezone.utc)
        rm = RiskManager(self.config, MagicMock())

        # Test prohibited account number
        intent_bad_acct = OrderIntent(
            ref_id="crypto_acct_test",
            account_number=QUARANTINED_CRYPTO_ACCOUNT,
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=2.00,
            effect="open",
            strategy_id="l2_long_call"
        )
        dec1 = rm.evaluate(intent_bad_acct, {"account_number": QUARANTINED_CRYPTO_ACCOUNT}, now=now)
        self.assertFalse(dec1.allowed)
        self.assertIn("prohibited", dec1.reason.lower())

        # Test crypto symbol
        intent_bad_sym = OrderIntent(
            ref_id="crypto_sym_test",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="BTC-USD",
            side="buy",
            quantity=1,
            limit_price=2.00,
            effect="open",
            strategy_id="l2_long_call"
        )
        dec2 = rm.evaluate(intent_bad_sym, {"account_number": "YOUR_RH_ACCOUNT_ID"}, now=now)
        self.assertFalse(dec2.allowed)
        self.assertIn("prohibited", dec2.reason.lower())


class TestExecutionSchemaConformanceStress(unittest.TestCase):
    """
    Stress-test ExecutionService payload serialization against Robinhood MCP schemas.
    Crucial: Must NEVER contain 'chain_symbol' or 'underlying_type' which trigger schema rejection.
    Must output positive limit price, integer quantity, explicit direction ('debit'/'credit'), and leg dicts.
    """

    def setUp(self):
        self.broker = MagicMock()
        self.ledger = MagicMock()
        self.ledger.path = Path("test_exec.db")
        self.config = {"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "manage"}
        self.exec_service = ExecutionService(self.config, self.ledger, self.broker)

    def test_single_leg_option_payload_conformance(self):
        """Stress: Single-leg option intent payload must conform strictly without forbidden fields."""
        intent = OrderIntent(
            ref_id="test_single_leg",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=2.0,
            limit_price=3.456,
            effect="open",
            strategy_id="l2_long_call",
            direction="debit",
            legs=({"option_id": "c_spy_590", "side": "buy", "position_effect": "open", "ratio_quantity": 1},)
        )
        payload = self.exec_service.payload(intent)

        # Forbidden schema fields
        self.assertNotIn("chain_symbol", payload)
        self.assertNotIn("underlying_type", payload)

        # Required fields
        self.assertEqual(payload["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertEqual(payload["type"], "limit")
        self.assertEqual(payload["time_in_force"], "gfd")
        self.assertEqual(payload["quantity"], "2")
        self.assertEqual(payload["price"], "3.46")
        self.assertEqual(payload["direction"], "debit")
        self.assertEqual(len(payload["legs"]), 1)
        self.assertEqual(payload["legs"][0]["option_id"], "c_spy_590")

    def test_multi_leg_option_payload_conformance(self):
        """Stress: Multi-leg option intent payload must format all legs and direction without forbidden fields."""
        legs = (
            {"option_id": "c_spy_590", "side": "buy", "position_effect": "open", "ratio_quantity": 1},
            {"option_id": "c_spy_595", "side": "sell", "position_effect": "open", "ratio_quantity": 1}
        )
        intent = OrderIntent(
            ref_id="test_vertical_spread",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=5.0,
            limit_price=2.10,
            effect="open",
            strategy_id="l3_verticaldebitspread",
            direction="debit",
            legs=legs
        )
        payload = self.exec_service.payload(intent)

        # Forbidden schema fields
        self.assertNotIn("chain_symbol", payload)
        self.assertNotIn("underlying_type", payload)

        # Conformance checks
        self.assertEqual(payload["quantity"], "5")
        self.assertEqual(payload["price"], "2.10")
        self.assertEqual(payload["direction"], "debit")
        self.assertEqual(len(payload["legs"]), 2)
        self.assertEqual(payload["legs"][0]["option_id"], "c_spy_590")
        self.assertEqual(payload["legs"][1]["option_id"], "c_spy_595")


if __name__ == "__main__":
    unittest.main()
