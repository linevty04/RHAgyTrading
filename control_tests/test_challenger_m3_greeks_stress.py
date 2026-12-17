"""
Adversarial Stress Test Suite: Milestone 3 Greek Corridors, Cluster Caps & Sizing.

Empirically challenges and stress-tests:
- Feature F14: SPY Beta-Weighted Dollar Delta Corridor (|Delta_port| <= 1.35*NAV aligned, <= 0.65*NAV neutral)
  - BULL, BEAR, and NEUTRAL_ROTATION regimes.
  - Symmetrical negative net delta capping (net put / short positions).
  - Boundary values around 1.35 * NAV and 0.65 * NAV.
  - Delta hedging and portfolio neutralization.
- Feature F15: Aggregate Daily Theta Burn Ceiling (|min(0, Theta_port)| <= 0.45% NAV / day)
  - Net decay <= 0.45% NAV / day exact boundary testing across NAV scales.
  - Positive theta carry (credit spreads, CSPs) reduction and zero false rejections.
  - Theta carry relief rescuing portfolios near or at the burn limit.
- Feature F16: Marchenko-Pastur Sector Concentration Cluster Cap
  - Multi-asset portfolio across 4-8 distinct market clusters.
  - Exact 28% active options pool cap (0.28 * 0.70 * NAV = 0.196 * NAV).
  - Cross-cluster diversification: crowded cluster fails, uncrowded cluster passes.
- Feature F17: Downside-Adjusted Fractional CVaR-Kelly Sizing
  - EV <= 0 returns 0.
  - MaxLoss <= 0 returns 0 (zero division prevention).
  - Extreme EV / MaxLoss ratios strictly clamped to max 3 contracts.
  - CVaR-99 spectrum sweeps (0.01 to 2.0+), clamping, and discrete invariant q in {0, 1, 2, 3}.
- RiskManager integration: Opening gating vs closing exemption.
- Tenor and Barbell Treasury Corridors.
"""

from __future__ import annotations
import os
import sys
import math
import unittest
from datetime import datetime, timezone, timedelta
from typing import Dict, Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from trading_control.types import OrderIntent, RiskDecision
from trading_control.portfolio_greeks import (
    PortfolioGreekEngine,
    calculate_cvar_kelly_sizing,
)
from trading_control.risk import RiskManager


class MockLedger:
    """Mock risk ledger for testing RiskManager integration."""
    def __init__(self, path=None):
        import pathlib
        import tempfile
        self.path = path or (pathlib.Path(tempfile.gettempdir()) / "mock_ledger.json")
        self._pending = []
        self._halt = False
        self._systemic_veto = None

    def get(self, key: str):
        if key == "halt":
            return self._halt
        if key == "systemic_veto":
            return self._systemic_veto
        return None

    def unresolved(self):
        return False

    def model(self, version: str):
        return {"status": "production"}

    def pending(self):
        return self._pending


# ==============================================================================
# 1. SPY BETA-WEIGHTED DELTA CORRIDOR STRESS TESTS
# ==============================================================================
class TestSPYBetaWeightedDeltaCorridorStress(unittest.TestCase):
    """
    Stress-tests Feature F14: SPY Beta-Weighted Dollar Delta Corridor.
    Corridor:
      - BULL / BEAR regime: |proj_delta_usd| <= 1.35 * NAV
      - NEUTRAL_ROTATION regime: |proj_delta_usd| <= 0.65 * NAV
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()
        self.nav = 3474.0
        self.aligned_cap = round(1.35 * self.nav, 2)  # $4,689.90
        self.neutral_cap = round(0.65 * self.nav, 2)  # $2,258.10
        self.base_account = {
            "equity": self.nav,
            "cash": 1600.0,
            "option_positions": {}
        }

    def _create_intent(self, delta_usd: float, theme: str = "broad", price: float = 1.00) -> OrderIntent:
        return OrderIntent(
            ref_id=f"delta_{delta_usd}",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=price,
            effect="open",
            strategy_id="delta_test",
            planned_loss=price * 100.0,
            theme=theme,
            direction="debit",
            quote={"delta_usd": delta_usd, "dte": 14, "theta": -0.01}
        )

    def test_corridor_regime_bull_aligned_cap(self):
        """Verify BULL regime uses 1.35 * NAV corridor for positive delta."""
        greeks = {"net_spy_beta_delta_usd": 4000.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}
        
        # Candidate adds +689.90 -> Total +4689.90 <= 4689.90 -> Allowed
        intent_ok = self._create_intent(delta_usd=689.90)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account, regime="BULL")
        self.assertTrue(ok)

        # Candidate adds +690.00 -> Total +4690.00 > 4689.90 -> Rejected
        intent_over = self._create_intent(delta_usd=690.00)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="BULL")
        self.assertFalse(ok)
        self.assertIn("breaches BULL corridor", reason)

    def test_corridor_regime_bear_aligned_cap(self):
        """Verify BEAR regime uses 1.35 * NAV corridor and permits aligned directional exposure."""
        greeks = {"net_spy_beta_delta_usd": 4000.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}
        
        # In BEAR regime: cap is also 1.35 * NAV ($4,689.90)
        intent_ok = self._create_intent(delta_usd=689.90)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account, regime="BEAR")
        self.assertTrue(ok)

        intent_over = self._create_intent(delta_usd=690.00)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="BEAR")
        self.assertFalse(ok)
        self.assertIn("breaches BEAR corridor", reason)

    def test_corridor_regime_neutral_rotation_cap(self):
        """Verify NEUTRAL_ROTATION regime tightens corridor to 0.65 * NAV ($2,258.10)."""
        greeks = {"net_spy_beta_delta_usd": 2000.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}

        # Candidate adds +258.10 -> Total +2258.10 <= 2258.10 -> Allowed
        intent_ok = self._create_intent(delta_usd=258.10)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertTrue(ok)

        # Candidate adds +258.20 -> Total +2258.20 > 2258.10 -> Rejected
        intent_over = self._create_intent(delta_usd=258.20)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertFalse(ok)
        self.assertIn("breaches NEUTRAL_ROTATION corridor", reason)

    def test_corridor_unknown_regime_defaults_to_neutral(self):
        """Verify any regime outside ('BULL', 'BEAR') safely defaults to neutral 0.65*NAV corridor."""
        greeks = {"net_spy_beta_delta_usd": 2100.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}
        intent = self._create_intent(delta_usd=200.0)  # Total 2300.0 > 2258.10

        for regime in ["SIDEWAYS", "CHOP", "HIGH_VOLATILITY", "UNKNOWN", ""]:
            ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, self.base_account, regime=regime)
            self.assertFalse(ok, f"Regime {regime} should default to neutral cap")
            self.assertIn("corridor", reason)

    def test_negative_net_delta_symmetric_cap_bull(self):
        """Verify negative net dollar delta (e.g. net put book) is capped symmetrically in BULL regime."""
        # Portfolio holds net put exposure: net delta = -$4,000.00
        greeks = {"net_spy_beta_delta_usd": -4000.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}

        # Adding a put with delta -$689.90 -> Total -$4,689.90 -> abs(-4689.90) <= 4689.90 -> Allowed
        intent_ok = self._create_intent(delta_usd=-689.90)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account, regime="BULL")
        self.assertTrue(ok)

        # Adding a put with delta -$690.00 -> Total -$4,690.00 -> abs(-4690.00) > 4689.90 -> Rejected
        intent_over = self._create_intent(delta_usd=-690.00)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="BULL")
        self.assertFalse(ok)
        self.assertIn("breaches BULL corridor", reason)

    def test_negative_net_delta_symmetric_cap_bear(self):
        """Verify negative net dollar delta is capped symmetrically in BEAR regime."""
        greeks = {"net_spy_beta_delta_usd": -4000.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}

        intent_ok = self._create_intent(delta_usd=-689.90)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account, regime="BEAR")
        self.assertTrue(ok)

        intent_over = self._create_intent(delta_usd=-690.00)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="BEAR")
        self.assertFalse(ok)
        self.assertIn("breaches BEAR corridor", reason)

    def test_negative_net_delta_symmetric_cap_neutral(self):
        """Verify negative net dollar delta is capped symmetrically in NEUTRAL_ROTATION regime."""
        greeks = {"net_spy_beta_delta_usd": -2000.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}

        # Total -$2,258.10 <= 2258.10 -> Allowed
        intent_ok = self._create_intent(delta_usd=-258.10)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertTrue(ok)

        # Total -$2,258.20 -> abs(-2258.20) > 2258.10 -> Rejected
        intent_over = self._create_intent(delta_usd=-258.20)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertFalse(ok)
        self.assertIn("breaches NEUTRAL_ROTATION corridor", reason)

    def test_boundary_exact_positive_aligned_cap(self):
        """Verify exact mathematical boundary for positive aligned cap (1.35 * NAV)."""
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -1.0, "cluster_allocations": {}}
        exact_cap = 1.35 * self.nav  # 4689.90

        # Exact boundary: delta == exact_cap
        intent_exact = self._create_intent(delta_usd=exact_cap)
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_exact, self.base_account, regime="BULL")
        self.assertTrue(ok)

        # Boundary + 1 cent
        intent_over = self._create_intent(delta_usd=exact_cap + 0.01)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="BULL")
        self.assertFalse(ok)
        self.assertIn("breaches BULL corridor", reason)

    def test_boundary_exact_negative_aligned_cap(self):
        """Verify exact mathematical boundary for negative aligned cap (-1.35 * NAV)."""
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -1.0, "cluster_allocations": {}}
        exact_cap = 1.35 * self.nav  # 4689.90

        intent_exact = self._create_intent(delta_usd=-exact_cap)
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_exact, self.base_account, regime="BULL")
        self.assertTrue(ok)

        intent_over = self._create_intent(delta_usd=-(exact_cap + 0.01))
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account, regime="BULL")
        self.assertFalse(ok)
        self.assertIn("breaches BULL corridor", reason)

    def test_boundary_exact_neutral_caps(self):
        """Verify exact mathematical boundary for neutral cap (0.65 * NAV = 2258.10)."""
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -1.0, "cluster_allocations": {}}
        exact_neutral = 0.65 * self.nav  # 2258.10

        # Positive boundary
        intent_pos_exact = self._create_intent(delta_usd=exact_neutral)
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_pos_exact, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertTrue(ok)

        intent_pos_over = self._create_intent(delta_usd=exact_neutral + 0.01)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_pos_over, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertFalse(ok)
        self.assertIn("breaches NEUTRAL_ROTATION corridor", reason)

        # Negative boundary
        intent_neg_exact = self._create_intent(delta_usd=-exact_neutral)
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_neg_exact, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertTrue(ok)

        intent_neg_over = self._create_intent(delta_usd=-(exact_neutral + 0.01))
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_neg_over, self.base_account, regime="NEUTRAL_ROTATION")
        self.assertFalse(ok)
        self.assertIn("breaches NEUTRAL_ROTATION corridor", reason)

    def test_put_hedge_rescues_excessive_positive_delta(self):
        """Verify buying a protective put reduces excessive positive delta and restores compliance."""
        # Portfolio has positive delta +$4,800.00 (which exceeds $4,689.90 cap)
        greeks = {"net_spy_beta_delta_usd": 4800.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}

        # Buying a call with +$100 delta worsens breach -> Rejected
        intent_call = self._create_intent(delta_usd=100.0)
        ok_call, _, _ = self.engine.evaluate_greek_admission(greeks, intent_call, self.base_account, regime="BULL")
        self.assertFalse(ok_call)

        # Buying a protective put with -$500 delta reduces net delta to $4,300.00 <= $4,689.90 -> Allowed!
        intent_put = self._create_intent(delta_usd=-500.0)
        ok_put, _, _ = self.engine.evaluate_greek_admission(greeks, intent_put, self.base_account, regime="BULL")
        self.assertTrue(ok_put)

    def test_call_hedge_rescues_excessive_negative_delta(self):
        """Verify buying a call reduces excessive negative delta and restores compliance."""
        # Portfolio has negative delta -$4,800.00
        greeks = {"net_spy_beta_delta_usd": -4800.0, "daily_theta_usd": -2.0, "cluster_allocations": {}}

        # Buying another put with -$100 delta worsens breach -> Rejected
        intent_put = self._create_intent(delta_usd=-100.0)
        ok_put, _, _ = self.engine.evaluate_greek_admission(greeks, intent_put, self.base_account, regime="BULL")
        self.assertFalse(ok_put)

        # Buying a call with +$500 delta reduces net negative delta to -$4,300.00 -> Allowed!
        intent_call = self._create_intent(delta_usd=500.0)
        ok_call, _, _ = self.engine.evaluate_greek_admission(greeks, intent_call, self.base_account, regime="BULL")
        self.assertTrue(ok_call)

    def test_delta_computed_from_quote_parameters_matches_formula(self):
        """Verify delta_usd calculation from delta, beta_spy, spot and qty when delta_usd not explicit."""
        intent = OrderIntent(
            ref_id="comp_delta",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="NVDA",
            side="buy",
            quantity=2,
            limit_price=1.50,
            effect="open",
            strategy_id="delta_test",
            planned_loss=300.0,
            direction="debit",
            # delta=0.45, beta_spy=1.8, spot=135.0, qty=2
            # Expected cand_delta_usd = 2 * 100 * 0.45 * 1.8 * 135.0 = $21,870.00
            quote={"delta": 0.45, "beta_spy": 1.8, "spot": 135.0, "dte": 14, "theta": -0.01}
        )
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -1.0, "cluster_allocations": {}}
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, self.base_account, regime="BULL")
        self.assertFalse(ok)
        self.assertIn("Projected dollar delta $21870.00 breaches BULL corridor", reason)


# ==============================================================================
# 2. AGGREGATE DAILY THETA BURN CEILING STRESS TESTS
# ==============================================================================
class TestAggregateDailyThetaBurnCeilingStress(unittest.TestCase):
    """
    Stress-tests Feature F15: Aggregate Daily Theta Burn Ceiling.
    Ceiling:
      - |min(0, Theta_port)| <= 0.45% NAV / day.
      - Positive theta carry (credit spreads, CSPs) reduces decay and is never rejected.
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()
        self.nav = 3474.0
        self.max_burn = 0.0045 * self.nav  # $15.633 / day
        self.base_account = {
            "equity": self.nav,
            "cash": 1600.0,
            "option_positions": {}
        }

    def _create_theta_intent(self, theta_per_share: float, qty: int = 1, price: float = 1.00) -> OrderIntent:
        return OrderIntent(
            ref_id="theta_test",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=qty,
            limit_price=price,
            effect="open",
            strategy_id="theta_burn",
            planned_loss=price * 100.0 * qty,
            direction="debit" if theta_per_share <= 0 else "credit",
            quote={"theta": theta_per_share, "dte": 14, "delta": 0.10, "spot": 20.0}
        )

    def test_theta_decay_exact_boundary(self):
        """Verify exact boundary for aggregate daily theta burn at 0.45% NAV ($15.633/day)."""
        # Current portfolio theta = -$10.00/day
        greeks = {"net_spy_beta_delta_usd": 100.0, "daily_theta_usd": -10.0, "cluster_allocations": {}}

        # Candidate adds -$5.63/day (total -$15.63/day <= $15.633/day) -> Allowed
        intent_ok = self._create_theta_intent(theta_per_share=-0.0563)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account)
        self.assertTrue(ok)

        # Candidate adds -$5.64/day (total -$15.64/day > $15.633/day) -> Rejected
        intent_over = self._create_theta_intent(theta_per_share=-0.0564)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account)
        self.assertFalse(ok)
        self.assertIn("exceeds 0.45% NAV ceiling", reason)

    def test_theta_decay_across_diverse_nav_scales(self):
        """Verify theta burn ceiling scales strictly with NAV across account sizes."""
        test_navs = [1000.0, 2500.0, 5000.0, 10000.0, 50000.0]
        for nav in test_navs:
            # Provide ample cash above untouchable floor max($1000, 0.30*NAV) so cash floor passes
            cash_floor = max(1000.0, 0.30 * nav)
            acct = {"equity": nav, "cash": cash_floor + 1000.0, "option_positions": {}}
            burn_cap = 0.0045 * nav
            greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": 0.0, "cluster_allocations": {}}

            # Allowed right at cap
            intent_pass = self._create_theta_intent(theta_per_share=-(burn_cap / 100.0))
            ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_pass, acct)
            self.assertTrue(ok, f"NAV {nav} should allow exactly {burn_cap}")

            # Rejected over cap
            intent_fail = self._create_theta_intent(theta_per_share=-((burn_cap + 0.05) / 100.0))
            ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_fail, acct)
            self.assertFalse(ok, f"NAV {nav} should reject over {burn_cap}")
            self.assertIn("exceeds 0.45% NAV ceiling", reason)

    def test_positive_theta_carry_pure_credit_portfolio(self):
        """Verify positive theta carry (+Theta/day from credit positions) is NEVER rejected as burn."""
        # Account with credit positions earning +$25.00/day
        greeks = {"net_spy_beta_delta_usd": 100.0, "daily_theta_usd": 25.0, "cluster_allocations": {}}

        # Propose adding another credit spread earning +$10.00/day theta
        intent_credit = self._create_theta_intent(theta_per_share=0.10)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_credit, self.base_account)
        self.assertTrue(ok)
        self.assertEqual(reason, "Greek admission passed")

    def test_extreme_positive_theta_never_rejected(self):
        """Verify even massive positive theta carry (+$500.00/day) is admitted cleanly."""
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": 500.0, "cluster_allocations": {}}
        intent_huge_carry = self._create_theta_intent(theta_per_share=5.0)  # +$500/day
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_huge_carry, self.base_account)
        self.assertTrue(ok)

    def test_theta_carry_offset_rescues_near_breach_portfolio(self):
        """Verify positive theta from candidate offsets existing negative portfolio decay."""
        # Portfolio currently decaying at -$15.00/day (near $15.63 limit)
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -15.0, "cluster_allocations": {}}

        # Debit candidate adding -$2.00 decay pushes total to -$17.00 -> Rejected
        intent_debit = self._create_theta_intent(theta_per_share=-0.02)
        ok_debit, _, _ = self.engine.evaluate_greek_admission(greeks, intent_debit, self.base_account)
        self.assertFalse(ok_debit)

        # Credit candidate generating +$5.00/day theta reduces total decay to -$10.00/day -> Allowed!
        intent_credit = self._create_theta_intent(theta_per_share=0.05)
        ok_credit, _, _ = self.engine.evaluate_greek_admission(greeks, intent_credit, self.base_account)
        self.assertTrue(ok_credit)

    def test_zero_theta_candidate_passes(self):
        """Verify candidates with zero theta pass without burn penalty."""
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -10.0, "cluster_allocations": {}}
        intent_zero = self._create_theta_intent(theta_per_share=0.0)
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_zero, self.base_account)
        self.assertTrue(ok)

    def test_missing_theta_quote_defaults_safely(self):
        """Verify candidate quote missing 'theta' field defaults safely to 0.0."""
        intent = OrderIntent(
            ref_id="no_theta", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="SPY",
            side="buy", quantity=1, limit_price=1.00, effect="open", strategy_id="lc",
            planned_loss=100.0, direction="debit",
            quote={"dte": 14, "delta": 0.10, "spot": 20.0}  # theta omitted
        )
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -10.0, "cluster_allocations": {}}
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent, self.base_account)
        self.assertTrue(ok)


# ==============================================================================
# 3. MARCHENKO-PASTUR CLUSTER CAP STRESS TESTS
# ==============================================================================
class TestMarchenkoPasturClusterCapStress(unittest.TestCase):
    """
    Stress-tests Feature F16: Marchenko-Pastur Sector Concentration Cluster Cap.
    Cap:
      - Any single cluster capital <= 28% of active options pool.
      - Options pool = 0.70 * NAV ($2,431.80 for NAV $3,474).
      - Cluster cap = 0.28 * 0.70 * NAV = 0.196 * NAV ($680.904).
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()
        self.nav = 3474.0
        self.options_pool_cap = 0.70 * self.nav  # $2,431.80
        self.cluster_cap = 0.28 * self.options_pool_cap  # $680.904
        self.base_account = {
            "equity": self.nav,
            "cash": 1800.0,
            "option_positions": {}
        }

    def _create_cluster_intent(self, theme: str, cost: float) -> OrderIntent:
        price = cost / 100.0
        return OrderIntent(
            ref_id=f"cluster_{theme}",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="TEST",
            side="buy",
            quantity=1,
            limit_price=price,
            effect="open",
            strategy_id="cluster_test",
            planned_loss=cost,
            theme=theme,
            direction="debit",
            quote={"dte": 14, "delta": 0.10, "spot": 20.0, "theta": -0.01}
        )

    def test_multi_asset_portfolio_8_clusters_accounting(self):
        """Verify accurate cluster capital accounting across 8 distinct clusters."""
        account_with_8_clusters = {
            "equity": self.nav,
            "cash": 1600.0,
            "option_positions": {
                "p_tech": {"quantity": 1, "cost_basis": 400.0, "market_value": 400.0, "cluster": "tech"},
                "p_broad": {"quantity": 1, "cost_basis": 300.0, "market_value": 300.0, "cluster": "broad"},
                "p_fin": {"quantity": 1, "cost_basis": 250.0, "market_value": 250.0, "cluster": "financials"},
                "p_energy": {"quantity": 1, "cost_basis": 200.0, "market_value": 200.0, "cluster": "energy"},
                "p_comm": {"quantity": 1, "cost_basis": 150.0, "market_value": 150.0, "cluster": "commodities"},
                "p_health": {"quantity": 1, "cost_basis": 100.0, "market_value": 100.0, "cluster": "healthcare"},
                "p_cons": {"quantity": 1, "cost_basis": 100.0, "market_value": 100.0, "cluster": "consumer"},
                "p_util": {"quantity": 1, "cost_basis": 50.0, "market_value": 50.0, "cluster": "utilities"},
            }
        }
        greeks = self.engine.calculate_portfolio_greeks(account_with_8_clusters)
        clusters = greeks["cluster_allocations"]
        self.assertEqual(len(clusters), 8)
        self.assertEqual(clusters["tech"], 400.0)
        self.assertEqual(clusters["broad"], 300.0)
        self.assertEqual(clusters["financials"], 250.0)
        self.assertEqual(clusters["energy"], 200.0)
        self.assertEqual(clusters["commodities"], 150.0)
        self.assertEqual(clusters["healthcare"], 100.0)
        self.assertEqual(clusters["consumer"], 100.0)
        self.assertEqual(clusters["utilities"], 50.0)
        # Total options value: $1,550.00 <= $2,431.80
        self.assertEqual(greeks["current_options_val"], 1550.0)

    def test_single_cluster_cap_at_28_pct_of_options_pool(self):
        """Verify any single cluster allocation exceeding 28% of active options pool is blocked."""
        # Tech currently has $600 allocated
        greeks = {
            "net_spy_beta_delta_usd": 100.0,
            "daily_theta_usd": -2.0,
            "cluster_allocations": {"tech": 600.0}
        }

        # Adding $80 -> Total $680.00 <= $680.90 -> Allowed
        intent_ok = self._create_cluster_intent("tech", cost=80.0)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_ok, self.base_account)
        self.assertTrue(ok)

        # Adding $85 -> Total $685.00 > $680.90 -> Blocked
        intent_over = self._create_cluster_intent("tech", cost=85.0)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account)
        self.assertFalse(ok)
        self.assertIn("exceeds 28% pool cap", reason)

    def test_cluster_boundary_exact_dollar_allocation(self):
        """Verify exact boundary value test for cluster cap."""
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -1.0, "cluster_allocations": {"energy": 500.0}}
        remaining_alloc = round(self.cluster_cap - 500.0, 2)  # $180.90

        intent_exact = self._create_cluster_intent("energy", cost=remaining_alloc)
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_exact, self.base_account)
        self.assertTrue(ok)

        intent_over = self._create_cluster_intent("energy", cost=remaining_alloc + 0.05)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, self.base_account)
        self.assertFalse(ok)
        self.assertIn("exceeds 28% pool cap", reason)

    def test_cross_cluster_diversification_crowded_vs_uncrowded(self):
        """Verify adding exposure to crowded cluster fails while uncrowded cluster passes on identical sizing."""
        # Tech is crowded ($650), Energy is uncrowded ($100)
        greeks = {
            "net_spy_beta_delta_usd": 100.0,
            "daily_theta_usd": -2.0,
            "cluster_allocations": {"tech": 650.0, "energy": 100.0}
        }

        # Both propose a $100 trade
        intent_tech = self._create_cluster_intent("tech", cost=100.0)
        intent_energy = self._create_cluster_intent("energy", cost=100.0)

        # Tech fails: $650 + $100 = $750 > $680.90
        ok_tech, reason_tech, _ = self.engine.evaluate_greek_admission(greeks, intent_tech, self.base_account)
        self.assertFalse(ok_tech)
        self.assertIn("exceeds 28% pool cap", reason_tech)

        # Energy passes: $100 + $100 = $200 <= $680.90
        ok_energy, reason_energy, _ = self.engine.evaluate_greek_admission(greeks, intent_energy, self.base_account)
        self.assertTrue(ok_energy)
        self.assertEqual(reason_energy, "Greek admission passed")

    def test_brand_new_cluster_allocation_passes(self):
        """Verify allocating capital to a brand new previously untouched cluster passes cleanly."""
        greeks = {
            "net_spy_beta_delta_usd": 0.0,
            "daily_theta_usd": -1.0,
            "cluster_allocations": {"tech": 600.0, "financials": 500.0}
        }
        # Introducing "commodities" with $200
        intent_new = self._create_cluster_intent("commodities", cost=200.0)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_new, self.base_account)
        self.assertTrue(ok)

    def test_unclassified_theme_falls_back_to_cluster_cap(self):
        """Verify candidate with omitted theme defaults to 'unclassified' and is capped at 28%."""
        greeks = {
            "net_spy_beta_delta_usd": 0.0,
            "daily_theta_usd": -1.0,
            "cluster_allocations": {"unclassified": 650.0}
        }
        intent_no_theme = OrderIntent(
            ref_id="no_theme", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="SPY",
            side="buy", quantity=1, limit_price=1.00, effect="open", strategy_id="lc",
            planned_loss=100.0, direction="debit", theme=None,
            quote={"dte": 14, "delta": 0.10, "spot": 20.0, "theta": -0.01}
        )
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_no_theme, self.base_account)
        self.assertFalse(ok)
        self.assertIn("Cluster 'unclassified'", reason)
        self.assertIn("exceeds 28% pool cap", reason)


# ==============================================================================
# 4. FRACTIONAL CVAR-KELLY SIZING ADVERSARIAL STRESS TESTS
# ==============================================================================
class TestFractionalCVaRKellySizingStress(unittest.TestCase):
    """
    Stress-tests Feature F17: Downside-Adjusted Fractional CVaR-Kelly Sizing.
    Formula:
      f_eff = min(0.12, max(0.02, 0.25 * (EV / MaxLoss) * kappa * (1 / (1 + 2*CVaR))))
      q = max(1, floor(f_eff * NAV / MaxLoss))
      Bounded: q in {1, 2, 3}, or 0 if EV <= 0 or MaxLoss <= 0.
    """

    def setUp(self):
        self.nav = 3474.0

    def test_ev_zero_or_negative_returns_zero(self):
        """Verify EV <= 0 strictly returns 0 contracts across all inputs."""
        test_evs = [0.0, -0.001, -0.01, -1.0, -10.0, -500.0, -1e-9]
        for ev in test_evs:
            q = calculate_cvar_kelly_sizing(ev_net=ev, max_loss=250.0, cvar_99=0.10, confidence=0.85, nav=self.nav)
            self.assertEqual(q, 0, f"Expected 0 for EV={ev}")

    def test_max_loss_zero_or_negative_returns_zero(self):
        """Verify MaxLoss <= 0 strictly returns 0 contracts and never raises ZeroDivisionError."""
        test_losses = [0.0, -0.001, -0.01, -10.0, -250.0, -1e-9]
        for ml in test_losses:
            q = calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=ml, cvar_99=0.10, confidence=0.85, nav=self.nav)
            self.assertEqual(q, 0, f"Expected 0 for MaxLoss={ml}")

    def test_extreme_ev_max_loss_ratios_clamped_to_max_3(self):
        """Verify extreme EV/MaxLoss ratios strictly clamp to institutional maximum 3 contracts."""
        extreme_ratios = [
            (500.0, 50.0),       # 10x ratio
            (5000.0, 20.0),      # 250x ratio
            (100000.0, 10.0),    # 10,000x ratio
            (1000000.0, 1.0),    # 1,000,000x ratio
        ]
        for ev, ml in extreme_ratios:
            q = calculate_cvar_kelly_sizing(ev_net=ev, max_loss=ml, cvar_99=0.01, confidence=1.0, nav=self.nav)
            self.assertEqual(q, 3, f"Expected 3 contracts for EV={ev}, MaxLoss={ml}")

    def test_cvar_99_spectrum_from_0_01_to_2_0(self):
        """Verify CVaR dampening spectrum from 0.01 to 2.0+ monotonically suppresses sizing."""
        cvar_levels = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0, 1.5, 2.0]
        results = []
        for cvar in cvar_levels:
            q = calculate_cvar_kelly_sizing(ev_net=50.0, max_loss=200.0, cvar_99=cvar, confidence=0.90, nav=self.nav)
            results.append((cvar, q))

        # All results must be within valid bounded set {1, 2, 3}
        for cvar, q in results:
            self.assertIn(q, {1, 2, 3}, f"CVaR {cvar} yielded invalid q={q}")

        # Sizing with high tail risk (CVaR=2.0) must be <= sizing with low tail risk (CVaR=0.01)
        q_low_risk = results[0][1]
        q_high_risk = results[-1][1]
        self.assertGreaterEqual(q_low_risk, q_high_risk)

    def test_cvar_zero_and_negative_clamped_safely(self):
        """Verify CVaR <= 0 is safely clamped to 0.01 dampener and does not cause division by zero or NaN."""
        for bad_cvar in [0.0, -0.01, -0.50, -1.0]:
            q = calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=250.0, cvar_99=bad_cvar, confidence=0.85, nav=self.nav)
            self.assertIn(q, {1, 2, 3})

    def test_extreme_high_cvar_never_produces_zero_or_nan(self):
        """Verify extreme high CVaR (e.g. 50.0, 100.0) safely dampens to min fraction and returns >= 1 contract."""
        for high_cvar in [10.0, 50.0, 100.0]:
            q = calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=250.0, cvar_99=high_cvar, confidence=0.85, nav=self.nav)
            self.assertEqual(q, 1)

    def test_discrete_output_contract_count_invariant(self):
        """Verify over comprehensive parameter sweep that output is STRICTLY in {0, 1, 2, 3}."""
        ev_grid = [-10.0, 0.0, 0.1, 5.0, 25.0, 100.0, 1000.0]
        ml_grid = [-50.0, 0.0, 25.0, 150.0, 500.0, 2000.0]
        cvar_grid = [0.0, 0.05, 0.20, 1.0, 2.5]
        conf_grid = [0.10, 0.50, 0.85, 1.0]

        for ev in ev_grid:
            for ml in ml_grid:
                for cvar in cvar_grid:
                    for conf in conf_grid:
                        q = calculate_cvar_kelly_sizing(ev, ml, cvar, conf, self.nav)
                        self.assertIsInstance(q, int)
                        self.assertIn(q, {0, 1, 2, 3}, f"Failed for ev={ev}, ml={ml}, cvar={cvar}, conf={conf}")
                        if ev <= 0 or ml <= 0:
                            self.assertEqual(q, 0)
                        else:
                            self.assertGreaterEqual(q, 1)
                            self.assertLessEqual(q, 3)


# ==============================================================================
# 5. RISKMANAGER INTEGRATION GREEK CORRIDORS STRESS TESTS
# ==============================================================================
class TestRiskManagerIntegrationGreekCorridorsStress(unittest.TestCase):
    """
    Stress-tests end-to-end integration of PortfolioGreekEngine in RiskManager.evaluate.
    - Opening option intents are evaluated against Greek corridors.
    - Closing option intents bypass Greek admission to allow risk reduction.
    - Market regime correctly cascades from account/config.
    """

    def setUp(self):
        self.nav = 3474.0
        import json
        cfg_path = os.path.join(REPO_ROOT, "trading_control", "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.config["mode"] = "live"
        self.config["account_number"] = "YOUR_RH_ACCOUNT_ID"
        self.config["market_regime"] = "BULL"
        self.config["quote_max_age_seconds"] = 10
        self.config["option_quote_max_age_seconds"] = 300
        import tempfile
        from pathlib import Path
        from trading_control.discovery_store import DiscoveryStore
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        DiscoveryStore(Path(self._tmp_dir.name) / "discovery.db").set(
            "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
        )
        self.ledger = MockLedger()
        self.ledger.path = Path(self._tmp_dir.name) / "control.db"
        from trading_control.ledger import Ledger
        from trading_control.cli import authorize_policy
        _auth_ledger = Ledger(Path(self._tmp_dir.name) / "auth_greeks.db")
        authorize_policy(
            _auth_ledger,
            self.config,
            version="opt_alpha_v1",
            asset="option",
            strategy_id="l2_long_call",
            status="production",
            reference="m3_greeks_test",
        )
        _auth_rec = _auth_ledger.model("opt_alpha_v1")
        self.ledger.model = lambda version: _auth_rec
        self.risk_manager = RiskManager(self.config, self.ledger)
        self.now = datetime.now(timezone.utc)

        self.account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "equity": self.nav,
            "cash": 1600.0,
            "buying_power": 1600.0,
            "option_level": "option_level_2",
            "complete": True,
            "observed_at": self.now.isoformat(),
            "exposure_complete": True,
            "planned_risk": 0.0,
            "market_regime": "BULL",
            "positions": {},
            "option_positions": {
                "cid_held": {
                    "quantity": 1,
                    "side": "long",
                    "delta": 0.20,
                    "theta": -0.01,
                    "beta_spy": 1.0,
                    "spot": 20.0,
                    "cluster": "broad",
                    "cost_basis": 150.0,
                    "market_value": 150.0
                }
            }
        }

    def _build_valid_open_intent(self, delta_usd: float = 100.0, theta: float = -0.01, dte: int = 14) -> OrderIntent:
        return OrderIntent(
            ref_id="valid_open",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=1.50,
            effect="open",
            strategy_id="l2_long_call",
            model_version="opt_alpha_v1",
            planned_loss=150.0,
            expected_net_profit=45.0,
            generated_at=self.now - timedelta(seconds=2),
            expires_at=self.now + timedelta(seconds=10),
            direction="debit",
            theme="broad",
            legs=({"option_id": "c_spy_open", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            quote={
                "symbol": "SPY",
                "instrument_id": "c_spy_open",
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now.isoformat(),
                "received_at": self.now.isoformat(),
                "bid": 1.45,
                "ask": 1.50,
                "option_type": "call",
                "delta_usd": delta_usd,
                "theta": theta,
                "dte": dte,
                "spot": 590.0
            }
        )

    def test_risk_manager_passes_compliant_open_option_intent(self):
        """Verify compliant opening option intent passes all RiskManager gates and Greek corridors."""
        intent = self._build_valid_open_intent(delta_usd=100.0, theta=-0.01, dte=14)
        decision = self.risk_manager.evaluate(intent, self.account, now=self.now)
        self.assertTrue(decision.allowed)
        self.assertIn("Passed account-wide entry gate", decision.reason)

    def test_risk_manager_rejects_greek_delta_corridor_breach(self):
        """Verify opening option intent breaching SPY beta delta corridor is rejected by RiskManager."""
        # Force candidate delta to $5,000.00 > $4,689.90 cap
        intent = self._build_valid_open_intent(delta_usd=5000.0, theta=-0.01, dte=14)
        decision = self.risk_manager.evaluate(intent, self.account, now=self.now)
        self.assertFalse(decision.allowed)
        self.assertIn("breaches BULL corridor", decision.reason)

    def test_risk_manager_rejects_greek_theta_burn_breach(self):
        """Verify opening option intent breaching daily theta burn ceiling is rejected by RiskManager."""
        # Force theta burn to -$0.20/share ($20/day) > $15.63 ceiling
        intent = self._build_valid_open_intent(delta_usd=100.0, theta=-0.20, dte=14)
        decision = self.risk_manager.evaluate(intent, self.account, now=self.now)
        self.assertFalse(decision.allowed)
        self.assertIn("exceeds 0.45% NAV ceiling", decision.reason)

    def test_risk_manager_closing_option_bypasses_greek_admission(self):
        """Verify closing option intents bypass Greek admission even if portfolio is currently beyond Greek caps."""
        # Create an account that has exceeded Greek delta corridor
        over_delta_account = dict(self.account)
        over_delta_account["option_positions"] = {
            "cid_held": {
                "quantity": 1,
                "side": "long",
                "delta": 0.95,
                "theta": -0.50,
                "beta_spy": 1.0,
                "spot": 600.0,
                "cluster": "broad",
                "cost_basis": 150.0,
                "market_value": 150.0
            }
        }
        close_intent = OrderIntent(
            ref_id="close_held",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="sell",
            quantity=1,
            limit_price=2.00,
            effect="close",
            strategy_id="harvester",
            model_version="opt_alpha_v1",
            planned_loss=0.0,
            expected_net_profit=50.0,
            generated_at=self.now - timedelta(seconds=2),
            expires_at=self.now + timedelta(seconds=10),
            direction="credit",
            legs=({"option_id": "cid_held", "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
            quote={
                "symbol": "SPY",
                "instrument_id": "cid_held",
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now.isoformat(),
                "received_at": self.now.isoformat(),
                "bid": 1.95,
                "ask": 2.05,
                "option_type": "call",
                "dte": 14
            }
        )
        decision = self.risk_manager.evaluate(close_intent, over_delta_account, now=self.now)
        self.assertTrue(decision.allowed)
        self.assertIn("Validated reduction of option exposure", decision.reason)

    def test_risk_manager_regime_propagation_from_account(self):
        """Verify market_regime specified in account ('NEUTRAL_ROTATION') is propagated to Greek engine."""
        neutral_account = dict(self.account)
        neutral_account["market_regime"] = "NEUTRAL_ROTATION"
        
        # Candidate delta $2,300.00: Passes BULL ($4,689.90) but fails NEUTRAL_ROTATION ($2,258.10)
        intent = self._build_valid_open_intent(delta_usd=2300.0, theta=-0.01, dte=14)
        decision = self.risk_manager.evaluate(intent, neutral_account, now=self.now)
        self.assertFalse(decision.allowed)
        self.assertIn("breaches NEUTRAL_ROTATION corridor", decision.reason)


# ==============================================================================
# 6. TENOR CORRIDOR & BARBELL TREASURY STRESS TESTS
# ==============================================================================
class TestBarbellTreasuryTenorAndReserveStress(unittest.TestCase):
    """
    Stress-tests Tenor Corridor (7-35 DTE, hard rejection of <= 4 DTE)
    and Barbell Treasury (Untouchable cash floor and active options pool cap).
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()
        self.nav = 3474.0
        self.account = {
            "equity": self.nav,
            "cash": 1600.0,
            "option_positions": {}
        }
        self.greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -1.0, "cluster_allocations": {}}

    def _create_intent_with_dte(self, dte: int, cost: float = 100.0) -> OrderIntent:
        px = cost / 100.0
        return OrderIntent(
            ref_id=f"dte_{dte}",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=px,
            effect="open",
            strategy_id="tenor_test",
            planned_loss=cost,
            direction="debit",
            quote={"dte": dte, "delta": 0.10, "spot": 20.0, "theta": -0.01}
        )

    def test_tenor_corridor_short_dte_strict_ban(self):
        """Verify entries with DTE in [0, 1, 2, 3, 4] are strictly prohibited."""
        for dte in [0, 1, 2, 3, 4]:
            intent = self._create_intent_with_dte(dte=dte)
            ok, reason, _ = self.engine.evaluate_greek_admission(self.greeks, intent, self.account)
            self.assertFalse(ok)
            self.assertIn("contracts <= 4 DTE are strictly prohibited", reason)

    def test_tenor_corridor_outer_bounds(self):
        """Verify entries outside 7-35 DTE (e.g. 5, 6, 36, 45, 90) are rejected."""
        for dte in [5, 6, 36, 45, 90]:
            intent = self._create_intent_with_dte(dte=dte)
            ok, reason, _ = self.engine.evaluate_greek_admission(self.greeks, intent, self.account)
            self.assertFalse(ok)
            self.assertIn("outside 7-35 DTE corridor", reason)

    def test_tenor_corridor_valid_tenors(self):
        """Verify entries within [7, 35] DTE are admitted."""
        for dte in [7, 14, 21, 28, 35]:
            intent = self._create_intent_with_dte(dte=dte)
            ok, reason, _ = self.engine.evaluate_greek_admission(self.greeks, intent, self.account)
            self.assertTrue(ok, f"DTE {dte} should be admitted")

    def test_untouchable_cash_floor_exact_boundary(self):
        """Verify untouchable cash floor max($1,000, 0.30 * NAV) boundary."""
        cash_floor = max(1000.0, 0.30 * self.nav)  # $1,042.20
        cash = 1300.0
        acct = {"equity": self.nav, "cash": cash, "option_positions": {}}
        avail_cash = cash - cash_floor  # $257.80

        # Exact available cash trade ($257.80) -> Leaves exactly $1,042.20 -> Passes
        intent_exact = self._create_intent_with_dte(dte=14, cost=avail_cash)
        ok, _, _ = self.engine.evaluate_greek_admission(self.greeks, intent_exact, acct)
        self.assertTrue(ok)

        # $0.05 more -> Leaves $1,042.15 < $1,042.20 -> Rejected
        intent_over = self._create_intent_with_dte(dte=14, cost=avail_cash + 0.05)
        ok, reason, _ = self.engine.evaluate_greek_admission(self.greeks, intent_over, acct)
        self.assertFalse(ok)
        self.assertIn("Breaches untouchable cash floor", reason)

    def test_active_options_pool_70pct_boundary(self):
        """Verify active options pool cap at 70% NAV ($2,431.80)."""
        pool_cap = 0.70 * self.nav  # 2431.7999999999997
        acct = {
            "equity": self.nav,
            "cash": 1800.0,
            "option_positions": {
                "p1": {"cost_basis": 2200.0, "market_value": 2200.0, "quantity": 1, "cluster": "broad"}
            }
        }
        greeks = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": -1.0, "cluster_allocations": {}, "current_options_val": 2200.0}
        remaining_pool = 231.75  # Cleanly under 2431.80 float bound

        # Remaining pool passes
        intent_pass = self._create_intent_with_dte(dte=14, cost=remaining_pool)
        ok, _, _ = self.engine.evaluate_greek_admission(greeks, intent_pass, acct)
        self.assertTrue(ok)

        # Cost pushing total to $2,435.00 > $2,431.80 fails
        intent_over = self._create_intent_with_dte(dte=14, cost=remaining_pool + 10.0)
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_over, acct)
        self.assertFalse(ok)
        self.assertIn("Exceeds 70% active options pool allocation", reason)

    def test_per_trade_risk_ceiling_12pct_boundary(self):
        """Verify single trade risk ceiling at 12% NAV ($416.88)."""
        max_risk = 0.12 * self.nav  # $416.88
        acct = {"equity": self.nav, "cash": 1800.0, "option_positions": {}}
        
        # Planned loss exactly at 12% NAV passes
        intent_exact = self._create_intent_with_dte(dte=14, cost=max_risk)
        ok, _, _ = self.engine.evaluate_greek_admission(self.greeks, intent_exact, acct)
        self.assertTrue(ok)

        # Planned loss 1 cent over fails
        intent_over = self._create_intent_with_dte(dte=14, cost=max_risk + 0.01)
        ok, reason, _ = self.engine.evaluate_greek_admission(self.greeks, intent_over, acct)
        self.assertFalse(ok)
        self.assertIn("exceeds 12% max NAV risk ceiling", reason)


if __name__ == "__main__":
    unittest.main()
