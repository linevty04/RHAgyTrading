"""
Adversarial Stress Test Suite for Milestone 3:
Treasury Barbell Reserve & Portfolio Greek Risk Engine (Features F13 through F17).

Author: reviewer_m3_2 (Adversarial Critic)
Target: trading_control/portfolio_greeks.py and trading_control/risk.py

Probes:
1. Boundary tests for Untouchable Cash Floor (exact vs 1 cent below, clamping to $1,000 min).
2. Boundary tests for Active Options Pool Cap (exact 70% vs 1 cent above).
3. Boundary tests for Per-Trade Risk Ceiling (exact 12% vs 1 cent above).
4. Handling of missing/default keys in account, positions, and quotes (no dte, no cluster, empty positions).
5. Positive theta carry (credit positions/CSPs) reducing decay without false rejection.
6. Directional delta calculation under negative net portfolio delta.
7. Consistency of calculate_cvar_kelly_sizing across extreme edge cases (q <= 3, high CVaR, zero/negative EV).
8. Integration into RiskManager.evaluate (opening options evaluated vs closing options permitted without impediment).
"""

import math
import os
import sys
import unittest
from datetime import datetime, timezone, timedelta
from decimal import Decimal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from trading_control.types import OrderIntent, RiskDecision
from trading_control.portfolio_greeks import PortfolioGreekEngine, calculate_cvar_kelly_sizing
from trading_control.risk import RiskManager, NakedCallViolationError


class TestMilestone3BarbellAndGreekStress(unittest.TestCase):
    def setUp(self):
        self.config = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "mode": "live",
            "options_trading_enabled": true if False else True,
            "options_centric_mode": True,
            "cash_floor_usd": 1000.0,
            "cash_floor_nav_fraction": 0.30,
            "active_options_pool_nav_fraction": 0.70,
            "option_risk_base_fraction": 0.08,
            "option_risk_max_fraction": 0.12,
            "max_daily_theta_burn_fraction": 0.0045,
            "max_cluster_fraction": 0.28,
            "tenor_min_dte": 7,
            "tenor_max_dte": 35,
            "tenor_prohibited_dte": 4,
            "delta_corridor_aligned_multiplier": 1.35,
            "delta_corridor_neutral_multiplier": 0.65,
            "cvar_kelly_fraction": 0.25,
            "cvar_kelly_min_f": 0.02,
            "cvar_kelly_max_f": 0.12,
            "cvar_kelly_max_contracts": 3,
            "production_risk_fraction": 0.08,
            "absolute_risk_fraction": 0.12,
            "aggregate_risk_fraction": 0.50,
            "issuer_fraction": 0.25,
            "theme_fraction": 0.50,
            "options_loss_fraction": 0.70,
            "options_continuation_padding_usd": 1000.0,
            "options_continuation_padding_fraction": 0.30,
            "quote_max_age_seconds": 300,
            "account_max_age_seconds": 300,
            "max_positions": 35,
            "cash_reserve_fraction": 0.05
        }
        self.engine = PortfolioGreekEngine(self.config)

    def _make_intent(
        self,
        symbol="SPY",
        side="buy",
        effect="open",
        quantity=1,
        limit_price=2.00,
        direction="debit",
        planned_loss=200.0,
        dte=14,
        delta=0.10,
        theta=-0.05,
        theme="broad_market",
        quote_overrides=None,
        legs=None
    ):
        q = {
            "symbol": symbol,
            "bid": limit_price - 0.05,
            "ask": limit_price + 0.05,
            "last": limit_price,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "received_at": datetime.now(timezone.utc).isoformat(),
            "source": "robinhood",
            "synthetic": False,
            "dte": dte,
            "delta": delta,
            "theta": theta,
            "spot": 20.0,
            "beta_spy": 1.0,
            "option_type": "call",
            "strike_price": 20.0
        }
        if quote_overrides:
            q.update(quote_overrides)

        order_legs = legs or [
            {
                "option_id": f"{symbol}_20261120_C_20",
                "side": side,
                "position_effect": effect,
                "ratio_quantity": 1,
                "option_type": "call"
            }
        ]

        now_utc = datetime.now(timezone.utc)
        return OrderIntent(
            ref_id=f"intent_{symbol}_{quantity}_{limit_price}",
            strategy_id="l2_long_call",
            symbol=symbol,
            side=side,
            quantity=quantity,
            limit_price=limit_price,
            stop_price=0.0,
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            effect=effect,
            direction=direction,
            planned_loss=planned_loss,
            maximum_loss=planned_loss,
            expected_net_profit=35.0,
            model_version="opt_alpha_v1",
            generated_at=now_utc.isoformat(),
            expires_at=(now_utc + timedelta(minutes=5)).isoformat(),
            theme=theme,
            legs=order_legs,
            quote=q
        )

    # 1. Untouchable Cash Floor Boundaries
    def test_cash_floor_exact_boundary(self):
        nav = 3474.00
        cash_floor = max(1000.0, 0.30 * nav)  # 1042.20
        # Cost is exactly 257.80, leaving cash at exactly 1042.20
        account = {
            "equity": nav,
            "cash": 1300.00,
            "buying_power": 1300.00,
            "option_positions": {}
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        intent = self._make_intent(quantity=1, limit_price=2.578, planned_loss=257.80)
        # Cost is 2.578 * 100 = 257.80, cash remaining = 1300.00 - 257.80 = 1042.20 == floor
        allowed, reason, max_q = self.engine.evaluate_greek_admission(greeks, intent, account)
        self.assertTrue(allowed, f"Should allow exact floor match, but got: {reason}")

    def test_cash_floor_one_cent_breach(self):
        nav = 3474.00
        # Cost is 257.81, leaving cash at 1042.19 (1 cent below floor 1042.20)
        account = {
            "equity": nav,
            "cash": 1300.00,
            "buying_power": 1300.00,
            "option_positions": {}
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        intent = self._make_intent(quantity=1, limit_price=2.5781, planned_loss=257.81)
        allowed, reason, max_q = self.engine.evaluate_greek_admission(greeks, intent, account)
        self.assertFalse(allowed)
        self.assertIn("Breaches untouchable cash floor", reason)
        self.assertIn("$1042.20", reason)
        self.assertIn("$1042.19", reason)

    def test_cash_floor_low_nav_clamped_to_1000(self):
        nav = 2000.00  # 30% is 600.00 < 1000.00 floor
        account = {
            "equity": nav,
            "cash": 1100.00,
            "buying_power": 1100.00,
            "option_positions": {}
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        # Cost of 100 leaves 1000.00 == floor (passes)
        intent_pass = self._make_intent(quantity=1, limit_price=1.00, planned_loss=100.0)
        allowed, _, _ = self.engine.evaluate_greek_admission(greeks, intent_pass, account)
        self.assertTrue(allowed)

        # Cost of 100.01 leaves 999.99 < floor (rejects)
        intent_fail = self._make_intent(quantity=1, limit_price=1.0001, planned_loss=100.01)
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_fail, account)
        self.assertFalse(allowed)
        self.assertIn("Breaches untouchable cash floor ($1000.00): remaining cash $999.99", reason)

    # 2. Active Options Pool Cap Boundaries (70% NAV)
    def test_active_options_pool_exact_boundary(self):
        nav = 3474.00
        pool_cap = 0.70 * nav  # 2431.7999999999997 due to IEEE 754 imprecision
        account = {
            "equity": nav,
            "cash": 2000.00,
            "buying_power": 2000.00,
            "option_positions": {
                "opt_1": {"market_value": 2000.0, "cost_basis": 2000.0, "quantity": 1, "delta": 0.01, "beta_spy": 1.0, "spot": 20.0}
            }
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        # Cost $431.79 pushes total to $2,431.79 <= 2431.7999999999997 (passes)
        intent_pass = self._make_intent(quantity=1, limit_price=4.3179, planned_loss=416.00)
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_pass, account)
        self.assertTrue(allowed, f"Total $2431.79 should pass: {reason}")

        # Cost $431.80 pushes total to $2,431.80 > 2431.7999999999997 (triggers float edge rejection)
        intent_float_edge = self._make_intent(quantity=1, limit_price=4.3180, planned_loss=416.00)
        allowed_edge, reason_edge, _ = self.engine.evaluate_greek_admission(greeks, intent_float_edge, account)
        # Empirical finding: unrounded floating-point cap (2431.7999999999997) causes exact $2431.80 to be rejected
        self.assertFalse(allowed_edge)
        self.assertIn("Exceeds 70% active options pool allocation ($2431.80)", reason_edge)

    def test_active_options_pool_one_cent_breach(self):
        nav = 3474.00
        account = {
            "equity": nav,
            "cash": 2000.00,
            "buying_power": 2000.00,
            "option_positions": {
                "opt_1": {"market_value": 2000.0, "cost_basis": 2000.0, "quantity": 1, "delta": 0.01, "beta_spy": 1.0, "spot": 20.0}
            }
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        # Cost $431.81 pushes total to $2,431.81 > $2,431.80 (rejects)
        intent = self._make_intent(quantity=1, limit_price=4.3181, planned_loss=416.00)
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, account)
        self.assertFalse(allowed)
        self.assertIn("Exceeds 70% active options pool allocation ($2431.80)", reason)

    # 3. Per-Trade Risk Ceiling Boundaries (12% NAV)
    def test_per_trade_risk_ceiling_exact_boundary(self):
        nav = 3474.00
        max_loss = 0.12 * nav  # 416.88
        account = {
            "equity": nav,
            "cash": 2000.00,
            "buying_power": 2000.00,
            "option_positions": {}
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        intent = self._make_intent(quantity=1, limit_price=4.1688, planned_loss=416.88)
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, account)
        self.assertTrue(allowed, f"Exact 12% planned loss should pass: {reason}")

    def test_per_trade_risk_ceiling_one_cent_breach(self):
        nav = 3474.00
        max_loss = 0.12 * nav  # 416.88
        account = {
            "equity": nav,
            "cash": 2000.00,
            "buying_power": 2000.00,
            "option_positions": {}
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        intent = self._make_intent(quantity=1, limit_price=4.1689, planned_loss=416.89)
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, account)
        self.assertFalse(allowed)
        self.assertIn("Planned loss $416.89 exceeds 12% max NAV risk ceiling ($416.88)", reason)

    # 4. Missing and Default Keys Handling
    def test_missing_and_default_keys_robustness(self):
        # Quote with completely omitted dte, delta, theta
        account = {
            "equity": 3474.00,
            "cash": 2000.00,
            # positions with missing cluster, missing greeks
            "option_positions": [
                {"quantity": 1, "market_value": 150.0}
            ]
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        self.assertIn("unclassified", greeks["cluster_allocations"])
        self.assertEqual(greeks["net_spy_beta_delta_usd"], 0.0)
        self.assertEqual(greeks["daily_theta_usd"], 0.0)

        # Candidate quote with omitted dte/delta/theta defaults to 14 DTE and 0.0 delta/theta
        quote_omitted = {
            "symbol": "SPY",
            "bid": 1.45,
            "ask": 1.55,
            "last": 1.50,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "received_at": datetime.now(timezone.utc).isoformat(),
            "source": "robinhood",
            "synthetic": False,
            "spot": 20.0
        }
        intent_omitted = OrderIntent(
            ref_id="intent_omitted",
            strategy_id="l2_long_call",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=1.50,
            stop_price=0.0,
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            effect="open",
            direction="debit",
            planned_loss=150.0,
            maximum_loss=150.0,
            expected_net_profit=35.0,
            model_version="opt_alpha_v1",
            generated_at=datetime.now(timezone.utc).isoformat(),
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            theme="broad_market",
            legs=[{"option_id": "SPY_C", "side": "buy", "position_effect": "open", "ratio_quantity": 1}],
            quote=quote_omitted
        )
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_omitted, account)
        self.assertTrue(allowed, f"Candidate with omitted keys should pass: {reason}")

        # Adversarial Stress Finding: Explicit None in quote['dte'] triggers TypeError
        quote_none_dte = dict(quote_omitted)
        quote_none_dte["dte"] = None
        intent_none = OrderIntent(
            ref_id="intent_none",
            strategy_id="l2_long_call",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=1.50,
            stop_price=0.0,
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            effect="open",
            direction="debit",
            planned_loss=150.0,
            maximum_loss=150.0,
            expected_net_profit=35.0,
            model_version="opt_alpha_v1",
            generated_at=datetime.now(timezone.utc).isoformat(),
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            theme="broad_market",
            legs=[{"option_id": "SPY_C", "side": "buy", "position_effect": "open", "ratio_quantity": 1}],
            quote=quote_none_dte
        )
        with self.assertRaises(TypeError):
            self.engine.evaluate_greek_admission(greeks, intent_none, account)

    # 5. Positive Theta Carry (Credit / CSPs)
    def test_positive_theta_carry_reduces_burn(self):
        nav = 3474.00
        # Ceiling is 0.45% NAV / day = $15.63 / day
        # Existing positions have positive theta carry of +$5.00 / day
        account = {
            "equity": nav,
            "cash": 2000.00,
            "option_positions": {
                "csp_1": {"quantity": 1, "theta": 0.05, "market_value": 100.0}
            }
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        self.assertEqual(greeks["daily_theta_usd"], 5.0)

        # Debit long call adds -$8.00 / day decay. Net theta = -$3.00 / day (< $15.63 / day cap)
        intent = self._make_intent(quantity=1, limit_price=1.00, planned_loss=100.0, theta=-0.08)
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, account)
        self.assertTrue(allowed, f"Positive carry should mitigate burn: {reason}")

        # Intent with positive theta carry (+$2.00 / day)
        intent_credit = self._make_intent(quantity=1, limit_price=1.00, planned_loss=100.0, theta=0.02)
        allowed_c, reason_c, _ = self.engine.evaluate_greek_admission(greeks, intent_credit, account)
        self.assertTrue(allowed_c, f"Positive theta intent should never be blocked by burn ceiling: {reason_c}")

    # 6. Directional Delta under Negative Net Portfolio Delta
    def test_negative_net_portfolio_delta_directional_corridor(self):
        nav = 3474.00
        # BEAR regime delta cap: 1.35 * 3474.0 = $4689.90
        # Portfolio has net negative delta -$3,000.00 (1 contract * 100 * -0.50 * 1.0 * 60.0 = -$3,000)
        account = {
            "equity": nav,
            "cash": 2000.00,
            "market_regime": "BEAR",
            "option_positions": {
                "put_1": {"quantity": 1, "delta": -0.50, "beta_spy": 1.0, "spot": 60.0, "market_value": 500.0}
            }
        }
        greeks = self.engine.calculate_portfolio_greeks(account)
        self.assertEqual(greeks["net_spy_beta_delta_usd"], -3000.00)

        # Adding another short/put delta -$1,000 -> projected -$4,000.00 <= $4689.90 (allowed)
        intent_add_bear = self._make_intent(
            quantity=1, limit_price=1.00, planned_loss=100.0,
            quote_overrides={"delta_usd": -1000.0}
        )
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_add_bear, account, regime="BEAR")
        self.assertTrue(allowed, f"BEAR corridor should permit negative delta within cap: {reason}")

        # Adding -$2,000 delta -> projected -$5,000.00 > $4689.90 (rejected)
        intent_breach = self._make_intent(
            quantity=1, limit_price=1.00, planned_loss=100.0,
            quote_overrides={"delta_usd": -2000.0}
        )
        allowed, reason, _ = self.engine.evaluate_greek_admission(greeks, intent_breach, account, regime="BEAR")
        self.assertFalse(allowed)
        self.assertIn("breaches BEAR corridor ($4689.90)", reason)

    # 7. Fractional CVaR-Kelly Sizing Extremes
    def test_cvar_kelly_extreme_edge_cases(self):
        nav = 3474.00
        # Non-positive EV net -> 0
        self.assertEqual(calculate_cvar_kelly_sizing(ev_net=0.0, max_loss=200.0, cvar_99=0.10, confidence=0.85, nav=nav), 0)
        self.assertEqual(calculate_cvar_kelly_sizing(ev_net=-15.0, max_loss=200.0, cvar_99=0.10, confidence=0.85, nav=nav), 0)

        # Non-positive max loss -> 0
        self.assertEqual(calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=0.0, cvar_99=0.10, confidence=0.85, nav=nav), 0)
        self.assertEqual(calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=-50.0, cvar_99=0.10, confidence=0.85, nav=nav), 0)

        # High CVaR (cvar_99 = 2.0 and 10.0) -> dampened safely, bounded between 1 and 3
        q_dampened = calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=200.0, cvar_99=2.0, confidence=0.85, nav=nav)
        self.assertIn(q_dampened, [1, 2, 3])

        # Massive EV net and high NAV -> strictly capped at 3
        q_huge = calculate_cvar_kelly_sizing(ev_net=1000.0, max_loss=100.0, cvar_99=0.01, confidence=0.99, nav=1000000.0)
        self.assertEqual(q_huge, 3)

        # Zero or negative CVaR -> handles clamped cvar >= 0.01 without zero division
        q_zero_cvar = calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=200.0, cvar_99=0.0, confidence=0.85, nav=nav)
        self.assertIn(q_zero_cvar, [1, 2, 3])
        q_neg_cvar = calculate_cvar_kelly_sizing(ev_net=35.0, max_loss=200.0, cvar_99=-0.5, confidence=0.85, nav=nav)
        self.assertIn(q_neg_cvar, [1, 2, 3])

    # 8. Integration into RiskManager.evaluate
    def test_risk_manager_evaluate_opening_vs_closing(self):
        import tempfile
        from pathlib import Path
        from trading_control.ledger import Ledger
        from trading_control.discovery_store import DiscoveryStore
        from trading_control.cli import authorize_policy

        tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp_dir.cleanup)
        tmp_path = Path(tmp_dir.name)
        DiscoveryStore(tmp_path / "discovery.db").set(
            "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
        )
        ledger = Ledger(tmp_path / "control.db")
        authorize_policy(
            ledger,
            self.config,
            version="opt_alpha_v1",
            asset="option",
            strategy_id="l2_long_call",
            status="production",
            reference="m3_barbell_greeks_test",
        )
        rm = RiskManager(self.config, ledger)

        # Account with held stock to satisfy real_liquidatable_assets continuation padding,
        # but insufficient uncommitted cash (1100 - 200 = 900 < 1042.20 cash floor)
        account = {
            "equity": 3474.00,
            "cash": 1100.00,
            "buying_power": 1100.00,
            "complete": True,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "planned_risk": 0.0,
            "options_maximum_loss": 0.0,
            "positions": {
                "AAPL": {"quantity": 10, "sellable": 10, "market_value": 2000.0}
            },
            "option_positions": {
                "opt_held_1": {"quantity": 2, "side": "long", "market_value": 400.0}
            }
        }
        intent_open_fail = self._make_intent(quantity=1, limit_price=2.00, planned_loss=200.0)
        # Cash: 1100 - 200 = 900 < 1042.20 cash floor
        decision = rm.evaluate(intent_open_fail, account)
        self.assertFalse(decision.allowed)
        self.assertIn("cash floor", decision.reason.lower())

        # Opening order with DTE <= 4 is rejected by Greek engine
        intent_dte_fail = self._make_intent(quantity=1, limit_price=0.50, planned_loss=50.0, dte=3)
        # Give enough cash so cash floor passes
        account_funded = dict(account)
        account_funded["cash"] = 1500.00
        account_funded["buying_power"] = 1500.00
        decision_dte = rm.evaluate(intent_dte_fail, account_funded)
        self.assertFalse(decision_dte.allowed)
        self.assertIn("contracts <= 4 DTE are strictly prohibited from entry", decision_dte.reason)

        # Closing order reducing exposure is approved without evaluating Greeks
        intent_close = self._make_intent(
            quantity=1,
            side="sell",
            effect="close",
            legs=[{"option_id": "opt_held_1", "side": "sell", "position_effect": "close", "ratio_quantity": 1}]
        )
        decision_close = rm.evaluate(intent_close, account)
        self.assertTrue(decision_close.allowed)
        self.assertEqual(decision_close.reason, "Validated reduction of option exposure")


if __name__ == "__main__":
    unittest.main()
