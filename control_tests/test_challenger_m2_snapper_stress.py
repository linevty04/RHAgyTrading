"""
Empirical Challenger Adversarial Stress Test Suite for Milestone 2:
Tick-Exact Option Price Snapper & Execution Pegging (Features F7 & F8).

File: control_tests/test_challenger_m2_snapper_stress.py

Challenge Mission & Test Matrix:
1. TestPriceSnapperMathematicalInvariantsStress:
   - 10,000-price exhaustive stress on Penny-Pilot ETF chains ($0.01 all levels).
   - 10,000-price exhaustive stress on Single-stock Penny-Pilot ($0.01 < $3.00, $0.05 >= $3.00).
   - 10,000-price exhaustive stress on Standard option chains ($0.05 < $3.00, $0.10 >= $3.00).
   - 5,000 Monte Carlo random float stress verifying mode invariants & monotonicity.
   - Floor mode invariant: snapped <= price + 1e-9 (maker buy never overshoots budget).
   - Ceil mode invariant: snapped >= price - 1e-9 (maker sell never undershoots minimum ask).
   - Nearest mode invariant: abs(snapped - price) <= tick / 2 + 1e-6.
   - Strict tick divisibility on both sides of cutoff boundaries.
2. TestFloatingPointPrecisionQuirksAndBoundaries:
   - Sub-penny IEEE-754 mantissa quirks: 2.999999999, 3.000000001, 0.05000000001, 0.04999999999, etc.
   - Boundary transition analysis right at $3.00 cutoff.
   - Extreme values: zero ($0.0), negative prices ($-0.01, $-100.0), sub-cent ($0.001), huge ($10,000.0).
   - Clamping invariant: snapped >= 0.01 (or >= below_tick).
   - Mode alias resilience: "floor", "down", "ceil", "up", "nearest", case insensitivity.
   - Malformed min_ticks resilience: None, empty dict, zero/negative ticks, string numeric values.
3. TestExecutionPeggingAndRiskRecalculationStress:
   - Maker buy floor snapping & loss reduction in ExecutionService.submit:
     limit_price snaps down, planned_loss & maximum_loss reduce consistently, expected_net_profit increases.
   - Maker sell ceil snapping: limit_price snaps up, ask never undersold.
   - Already aligned prices proceed with 0 extra review calls.
   - Collateral invariant for CashSecuredPut: planned_loss remains strike * 100 * qty post-snap.
   - Planned loss invariant for CoveredCall: planned_loss remains 0.0 post-snap.
   - Non-tick warning blocks immediately without snapping.
   - Persistent review failure post-snap blocks safely.
   - Robinhood MCP schema conformance: strict omission of chain_symbol and underlying_type.
"""

from datetime import datetime, timezone, timedelta
import json
import math
import os
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import MagicMock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from trading_control.option_strategies import snap_option_price
from trading_control.execution import ExecutionService
from trading_control.types import OrderIntent


class TestPriceSnapperMathematicalInvariantsStress(unittest.TestCase):
    """
    Exhaustive empirical stress tests verifying mathematical invariants across
    Penny-Pilot ETFs, Single-stock Penny-Pilot, and Standard option chains.
    """

    def setUp(self):
        self.penny_etf_ticks = {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00}
        self.single_stock_ticks = {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
        self.standard_ticks = {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}

    def test_penny_pilot_etf_10k_exhaustive_invariants(self):
        """
        Stress: 10,000 prices from $0.001 to $10.00 on Penny-Pilot ETF ($0.01 all levels).
        Invariants:
        - Floor: snapped <= p + 1e-9 (for p >= 0.01)
        - Ceil: snapped >= p - 1e-9
        - Nearest: abs(snapped - p) <= 0.005 + 1e-6 (for p >= 0.01)
        - Exact cent divisibility: snapped * 100 is an exact integer
        """
        for i in range(1, 10001):
            p = i * 0.001
            for mode in ("floor", "ceil", "nearest"):
                snapped = snap_option_price(p, self.penny_etf_ticks, mode=mode)

                # Divisibility invariant: exact cent increment
                self.assertAlmostEqual(
                    snapped * 100.0,
                    round(snapped * 100.0),
                    delta=1e-5,
                    msg=f"Penny ETF snapped {snapped} not a cent increment for p={p}, mode={mode}"
                )

                if mode == "floor" and p >= 0.01:
                    self.assertLessEqual(
                        snapped,
                        p + 1e-9,
                        msg=f"Floor {snapped} overshot price {p} on Penny ETF"
                    )
                elif mode == "ceil":
                    self.assertGreaterEqual(
                        snapped,
                        p - 1e-9,
                        msg=f"Ceil {snapped} undershot price {p} on Penny ETF"
                    )
                elif mode == "nearest" and p >= 0.01:
                    self.assertLessEqual(
                        abs(snapped - p),
                        0.005 + 1e-6,
                        msg=f"Nearest {snapped} exceeded 0.5-cent bound for price {p}"
                    )

    def test_single_stock_penny_pilot_10k_exhaustive_invariants(self):
        """
        Stress: 10,000 prices from $0.001 to $10.00 on Single-stock Penny-Pilot.
        $0.01 below $3.00, $0.05 at/above $3.00.
        Invariants:
        - Divisibility:
          If snapped < 3.00: snapped * 100 is integer.
          If snapped >= 3.00: snapped * 20 is integer.
        - Floor: snapped <= p + 1e-9 (for p >= 0.01).
        - Ceil: snapped >= p - 1e-9.
        - Nearest: distance bounded by local tick / 2.
        """
        cutoff = 3.00
        for i in range(1, 10001):
            p = i * 0.001
            for mode in ("floor", "ceil", "nearest"):
                snapped = snap_option_price(p, self.single_stock_ticks, mode=mode)

                # Tick divisibility invariant
                if snapped < cutoff:
                    self.assertAlmostEqual(
                        snapped * 100.0,
                        round(snapped * 100.0),
                        delta=1e-5,
                        msg=f"Sub-$3 snapped {snapped} not cent-aligned for p={p}"
                    )
                else:
                    self.assertAlmostEqual(
                        snapped * 20.0,
                        round(snapped * 20.0),
                        delta=1e-5,
                        msg=f"Post-$3 snapped {snapped} not nickel-aligned for p={p}"
                    )

                # Mode invariants
                if mode == "floor" and p >= 0.01:
                    self.assertLessEqual(
                        snapped,
                        p + 1e-9,
                        msg=f"Floor {snapped} overshot price {p}"
                    )
                elif mode == "ceil":
                    self.assertGreaterEqual(
                        snapped,
                        p - 1e-9,
                        msg=f"Ceil {snapped} undershot price {p}"
                    )
                elif mode == "nearest" and p >= 0.01:
                    # Near boundary ($2.95 to $3.05), maximum effective tick is 0.05
                    eff_tick = 0.01 if p < 2.95 else 0.05
                    self.assertLessEqual(
                        abs(snapped - p),
                        eff_tick / 2.0 + 1e-6,
                        msg=f"Nearest {snapped} distance exceeded bound for p={p}"
                    )

    def test_standard_options_10k_exhaustive_invariants(self):
        """
        Stress: 10,000 prices from $0.001 to $10.00 on Standard options.
        $0.05 below $3.00, $0.10 at/above $3.00.
        Invariants:
        - Divisibility:
          If snapped < 3.00: snapped * 20 is integer ($0.05 increments).
          If snapped >= 3.00: snapped * 10 is integer ($0.10 increments).
        - Floor: snapped <= p + 1e-9 (for p >= 0.05).
        - Ceil: snapped >= p - 1e-9.
        - Nearest: distance bounded by local tick / 2.
        """
        cutoff = 3.00
        for i in range(1, 10001):
            p = i * 0.001
            for mode in ("floor", "ceil", "nearest"):
                snapped = snap_option_price(p, self.standard_ticks, mode=mode)

                # Tick divisibility invariant
                if snapped < cutoff:
                    self.assertAlmostEqual(
                        snapped * 20.0,
                        round(snapped * 20.0),
                        delta=1e-5,
                        msg=f"Sub-$3 standard snapped {snapped} not $0.05-aligned for p={p}"
                    )
                else:
                    self.assertAlmostEqual(
                        snapped * 10.0,
                        round(snapped * 10.0),
                        delta=1e-5,
                        msg=f"Post-$3 standard snapped {snapped} not $0.10-aligned for p={p}"
                    )

                # Mode invariants
                if mode == "floor" and p >= 0.05:
                    self.assertLessEqual(
                        snapped,
                        p + 1e-9,
                        msg=f"Floor {snapped} overshot price {p} on standard chain"
                    )
                elif mode == "ceil":
                    self.assertGreaterEqual(
                        snapped,
                        p - 1e-9,
                        msg=f"Ceil {snapped} undershot price {p} on standard chain"
                    )
                elif mode == "nearest" and p >= 0.05:
                    eff_tick = 0.05 if p < 2.90 else 0.10
                    self.assertLessEqual(
                        abs(snapped - p),
                        eff_tick / 2.0 + 1e-6,
                        msg=f"Nearest {snapped} distance exceeded bound for p={p}"
                    )

    def test_monte_carlo_random_float_stress_5k(self):
        """
        Stress: 5,000 completely random floating point numbers with full IEEE-754 mantissa noise.
        Tests all 3 increment configs and validates:
        - Floor <= Price <= Ceil (for p >= local tick)
        - Floor <= Nearest <= Ceil
        - Snapped is strictly >= 0.01
        """
        rng = random.Random(42)
        configs = [self.penny_etf_ticks, self.single_stock_ticks, self.standard_ticks]

        for _ in range(5000):
            p = rng.uniform(0.0001, 100.0)
            for cfg in configs:
                f = snap_option_price(p, cfg, mode="floor")
                c = snap_option_price(p, cfg, mode="ceil")
                n = snap_option_price(p, cfg, mode="nearest")

                # Basic ordering invariants
                self.assertLessEqual(f, c, msg=f"Floor {f} > Ceil {c} for p={p}")
                self.assertGreaterEqual(n, f - 1e-9, msg=f"Nearest {n} < Floor {f} for p={p}")
                self.assertLessEqual(n, c + 1e-9, msg=f"Nearest {n} > Ceil {c} for p={p}")
                self.assertGreaterEqual(f, 0.01)
                self.assertGreaterEqual(c, 0.01)
                self.assertGreaterEqual(n, 0.01)

                below_tick = cfg["below_tick"]
                if p >= below_tick:
                    self.assertLessEqual(f, p + 1e-9)
                self.assertGreaterEqual(c, p - 1e-9)

    def test_price_ordering_monotonicity(self):
        """
        Stress: Verify mathematical monotonicity.
        For p1 <= p2, snap(p1, mode) <= snap(p2, mode) across all modes.
        """
        rng = random.Random(1337)
        for _ in range(1000):
            p1 = rng.uniform(0.01, 20.0)
            p2 = p1 + rng.uniform(0.0, 5.0)
            for cfg in (self.penny_etf_ticks, self.single_stock_ticks, self.standard_ticks):
                for mode in ("floor", "ceil", "nearest"):
                    s1 = snap_option_price(p1, cfg, mode=mode)
                    s2 = snap_option_price(p2, cfg, mode=mode)
                    self.assertLessEqual(
                        s1,
                        s2,
                        msg=f"Monotonicity violation: snap({p1})={s1} > snap({p2})={s2} for mode={mode}"
                    )


class TestFloatingPointPrecisionQuirksAndBoundaries(unittest.TestCase):
    """
    Stress tests for IEEE-754 mantissa noise, cutoff boundary transitions,
    extreme values, mode aliases, and malformed configuration inputs.
    """

    def setUp(self):
        self.single_stock = {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
        self.standard = {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
        self.penny_etf = {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00}
        self.penny_etf_ticks = self.penny_etf
        self.single_stock_ticks = self.single_stock
        self.standard_ticks = self.standard

    def test_sub_penny_epsilon_quirks(self):
        """
        Stress: Test floating point precision quirks at microsecond scale:
        2.999999999, 3.000000001, 0.05000000001, 0.04999999999, 2.95000000001, etc.
        """
        # Right below $3.00 cutoff
        self.assertEqual(snap_option_price(2.999999999, self.single_stock, "floor"), 2.99)
        self.assertEqual(snap_option_price(2.999999999, self.single_stock, "ceil"), 3.00)
        self.assertEqual(snap_option_price(2.999999999, self.single_stock, "nearest"), 3.00)

        # Right above $3.00 cutoff
        self.assertEqual(snap_option_price(3.000000001, self.single_stock, "floor"), 3.00)
        self.assertEqual(snap_option_price(3.000000001, self.single_stock, "ceil"), 3.05)
        self.assertEqual(snap_option_price(3.000000001, self.single_stock, "nearest"), 3.00)

        # Nickel precision quirks
        self.assertEqual(snap_option_price(0.05000000001, self.single_stock, "floor"), 0.05)
        self.assertEqual(snap_option_price(0.05000000001, self.single_stock, "ceil"), 0.05)
        self.assertEqual(snap_option_price(0.05000000001, self.single_stock, "nearest"), 0.05)

        self.assertEqual(snap_option_price(0.04999999999, self.single_stock, "floor"), 0.05)
        self.assertEqual(snap_option_price(0.04999999999, self.single_stock, "ceil"), 0.05)
        self.assertEqual(snap_option_price(0.04999999999, self.single_stock, "nearest"), 0.05)

        # Cent precision quirks
        self.assertEqual(snap_option_price(0.01000000001, self.single_stock, "floor"), 0.01)
        self.assertEqual(snap_option_price(0.01000000001, self.single_stock, "ceil"), 0.01)
        self.assertEqual(snap_option_price(0.00999999999, self.single_stock, "floor"), 0.01)
        self.assertEqual(snap_option_price(0.00999999999, self.single_stock, "ceil"), 0.01)

        # Dime precision quirks on standard chain
        self.assertEqual(snap_option_price(3.10000000001, self.standard, "floor"), 3.10)
        self.assertEqual(snap_option_price(3.10000000001, self.standard, "ceil"), 3.10)
        self.assertEqual(snap_option_price(3.09999999999, self.standard, "floor"), 3.10)
        self.assertEqual(snap_option_price(3.09999999999, self.standard, "ceil"), 3.10)

    def test_exact_boundary_transitions_around_cutoff(self):
        """
        Stress: Step through granular values across the $2.95 -> $3.05 transition corridor.
        Ensures proper snapping across the $3.00 boundary.
        """
        # Exactly $3.00
        self.assertEqual(snap_option_price(3.00, self.single_stock, "floor"), 3.00)
        self.assertEqual(snap_option_price(3.00, self.single_stock, "ceil"), 3.00)
        self.assertEqual(snap_option_price(3.00, self.single_stock, "nearest"), 3.00)

        # $2.99
        self.assertEqual(snap_option_price(2.99, self.single_stock, "floor"), 2.99)
        self.assertEqual(snap_option_price(2.99, self.single_stock, "ceil"), 2.99)
        self.assertEqual(snap_option_price(2.99, self.single_stock, "nearest"), 2.99)

        # $3.01
        self.assertEqual(snap_option_price(3.01, self.single_stock, "floor"), 3.00)
        self.assertEqual(snap_option_price(3.01, self.single_stock, "ceil"), 3.05)
        self.assertEqual(snap_option_price(3.01, self.single_stock, "nearest"), 3.00)

        # $3.04
        self.assertEqual(snap_option_price(3.04, self.single_stock, "floor"), 3.00)
        self.assertEqual(snap_option_price(3.04, self.single_stock, "ceil"), 3.05)
        self.assertEqual(snap_option_price(3.04, self.single_stock, "nearest"), 3.05)

        # $3.05
        self.assertEqual(snap_option_price(3.05, self.single_stock, "floor"), 3.05)
        self.assertEqual(snap_option_price(3.05, self.single_stock, "ceil"), 3.05)
        self.assertEqual(snap_option_price(3.05, self.single_stock, "nearest"), 3.05)

        # Standard chain at boundary: $2.96 snaps up to $3.00 on ceil
        self.assertEqual(snap_option_price(2.96, self.standard, "ceil"), 3.00)
        self.assertEqual(snap_option_price(2.96, self.standard, "floor"), 2.95)
        self.assertEqual(snap_option_price(2.96, self.standard, "nearest"), 2.95)

    def test_extreme_and_clamped_values(self):
        """
        Stress: Clamping invariants.
        Any zero, negative, or sub-cent price must clamp to >= $0.01 (or >= below_tick).
        """
        extremes = [0.0, -0.01, -0.05, -1.0, -99.99, -10000.0, 0.000001, 0.005]
        for val in extremes:
            for mode in ("floor", "ceil", "nearest"):
                res_single = snap_option_price(val, self.single_stock, mode=mode)
                self.assertGreaterEqual(res_single, 0.01, msg=f"Failed to clamp {val} on single stock")

                res_etf = snap_option_price(val, self.penny_etf_ticks, mode=mode)
                self.assertGreaterEqual(res_etf, 0.01, msg=f"Failed to clamp {val} on ETF")

                res_std = snap_option_price(val, self.standard_ticks, mode=mode)
                self.assertGreaterEqual(res_std, 0.05, msg=f"Failed to clamp {val} on standard chain")

        # Huge values
        self.assertEqual(snap_option_price(10000.03, self.single_stock, "floor"), 10000.00)
        self.assertEqual(snap_option_price(10000.03, self.single_stock, "ceil"), 10000.05)
        self.assertEqual(snap_option_price(10000.03, self.single_stock, "nearest"), 10000.05)

    def test_mode_string_resilience_and_aliases(self):
        """
        Stress: Mode case insensitivity and aliases:
        'floor', 'down', 'FLOOR', 'DOWN', 'Floor', 'Down'
        'ceil', 'up', 'CEIL', 'UP', 'Ceil', 'Up'
        'nearest', 'NEAREST', 'round', '', None
        """
        price = 3.42
        for m in ("floor", "down", "FLOOR", "DOWN", "Floor", "Down"):
            self.assertEqual(snap_option_price(price, self.single_stock, mode=m), 3.40)

        for m in ("ceil", "up", "CEIL", "UP", "Ceil", "Up"):
            self.assertEqual(snap_option_price(price, self.single_stock, mode=m), 3.45)

        for m in ("nearest", "NEAREST", "Nearest", "round", "", "unknown_mode"):
            self.assertEqual(snap_option_price(price, self.single_stock, mode=m), 3.40)

    def test_malformed_and_missing_min_ticks(self):
        """
        Stress: Robustness against None, empty dict, string numbers, and degenerate configurations.
        """
        # None min_ticks defaults safely to single-stock penny pilot ($3 cutoff, 0.01/0.05)
        self.assertEqual(snap_option_price(1.432, None, "nearest"), 1.43)
        self.assertEqual(snap_option_price(3.42, None, "floor"), 3.40)

        # Empty dict defaults safely
        self.assertEqual(snap_option_price(1.432, {}, "nearest"), 1.43)
        self.assertEqual(snap_option_price(3.42, {}, "floor"), 3.40)

        # Degenerate zero or negative ticks fall back safely
        degen = {"below_tick": 0, "above_tick": -0.05, "cutoff_price": 0}
        self.assertEqual(snap_option_price(1.432, degen, "nearest"), 1.43)
        self.assertEqual(snap_option_price(3.42, degen, "floor"), 3.40)

        # String-typed values parse safely
        str_ticks = {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}
        self.assertEqual(snap_option_price(1.432, str_ticks, "nearest"), 1.43)
        self.assertEqual(snap_option_price(3.42, str_ticks, "floor"), 3.40)

        # Non-dict types (e.g. string or list) default safely
        self.assertEqual(snap_option_price(1.432, "invalid_ticks", "nearest"), 1.43)


class TestExecutionPeggingAndRiskRecalculationStress(unittest.TestCase):
    """
    Stress tests verifying ExecutionService.submit:
    - Snapping limit_price via floor for buy orders and ceil for sell orders.
    - Consistency of planned_loss, maximum_loss, and expected_net_profit adjustments.
    - Ledger reserve amount matches post-snap planned loss.
    - MCP payload conforms strictly to place_option_order without forbidden fields.
    - Invariants for CSP and Covered Call collateral.
    - Safety fail-closed on non-tick broker warnings or persistent review failures.
    """

    def setUp(self):
        config_path = Path(REPO_ROOT) / "trading_control" / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                self.config = json.load(f)
        else:
            self.config = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "live",
                "quote_max_age_seconds": 60,
                "option_quote_max_age_seconds": 300,
                "account_max_age_seconds": 60,
                "cash_reserve_fraction": 0.05,
                "aggregate_risk_fraction": 0.12,
                "production_risk_fraction": 0.01
            }
        self.config["mode"] = "live"

        import tempfile
        from trading_control.discovery_store import DiscoveryStore
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        DiscoveryStore(Path(self._tmp_dir.name) / "discovery.db").set(
            "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
        )

        self.ledger = MagicMock()
        self.ledger.path = Path(self._tmp_dir.name) / "test_exec.db"
        self.ledger.get.return_value = None
        self.ledger.intent.return_value = None
        self.ledger.unresolved.return_value = False
        self.ledger.pending.return_value = []
        self.ledger.model.return_value = self._auth_option_model("l2_long_call")

        self.broker = MagicMock()
        self.service = ExecutionService(self.config, self.ledger, self.broker)

        self.now = datetime.now(timezone.utc)
        self.now_iso = self.now.isoformat()
        self.gen_iso = (self.now - timedelta(seconds=2)).isoformat()
        self.exp_iso = (self.now + timedelta(seconds=60)).isoformat()

        self.account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "option_level": "option_level_2",
            "equity": 10000.0,
            "buying_power": 10000.0,
            "cash": 10000.0,
            "positions": {"AAPL": {"quantity": 0}},
            "option_positions": {},
            "planned_risk": 0.0,
            "complete": True,
            "observed_at": self.now_iso
        }

    def _auth_option_model(self, strategy_id: str, version: str = "momentum_baseline"):
        from trading_control.ledger import Ledger
        from trading_control.cli import authorize_policy
        auth_ledger = Ledger(Path(self._tmp_dir.name) / f"auth_{strategy_id}.db")
        authorize_policy(
            auth_ledger,
            self.config,
            version=version,
            asset="option",
            strategy_id=strategy_id,
            status="production",
            reference=f"m2_snapper_{strategy_id}",
        )
        return auth_ledger.model(version)

    def test_execution_maker_buy_floor_snapping_and_loss_reduction(self):
        """
        Stress: Maker buy order submitted at non-tick price ($3.42) on single-stock ($0.05 tick).
        Broker review returns tick check warning.
        Verifies:
        - Snapped limit price becomes $3.40 (floor mode, never $3.45 ceil).
        - Planned loss reduces from $684.00 (3.42 * 100 * 2) to $680.00 (3.40 * 100 * 2).
        - Maximum loss reduces to $680.00.
        - Expected net profit increases by $4.00 (from $150.00 to $154.00).
        - Post-review risk decision recorded with snapped=True.
        - Ledger reserves exactly $680.00 (snapped planned loss).
        - Order payload submitted to broker has price='3.40' and quantity='2'.
        """
        self.broker.call.side_effect = [
            {"order_checks": {"price_tick": "Price 3.42 must be increment of 0.05"}},  # review 1
            {"order_checks": {}},  # review 2 (post-snap cleared)
            {"order": {"id": "ord_buy_1", "state": "submitted"}}  # place
        ]

        intent = OrderIntent(
            ref_id="intent_buy_floor_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="AAPL",
            side="buy",
            quantity=2.0,
            limit_price=3.42,
            effect="open",
            strategy_id="l2_long_call",
            model_version="momentum_baseline",
            direction="debit",
            planned_loss=684.0,
            maximum_loss=684.0,
            expected_net_profit=150.0,
            generated_at=self.gen_iso,
            expires_at=self.exp_iso,
            legs=({"option_id": "c_aapl_220", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            quote={
                "symbol": "AAPL",
                "bid": 3.35,
                "ask": 3.45,
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now_iso,
                "received_at": self.now_iso,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
            }
        )

        res = self.service.submit(intent, self.account)

        self.assertEqual(res["state"], "submitted")
        self.assertEqual(res["order_id"], "ord_buy_1")

        # Verify broker calls sequence
        calls = self.broker.call.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][0][0], "review_option_order")
        self.assertEqual(calls[0][0][1]["price"], "3.42")
        self.assertEqual(calls[1][0][0], "review_option_order")
        self.assertEqual(calls[1][0][1]["price"], "3.40")  # Floor snapped!
        self.assertEqual(calls[2][0][0], "place_option_order")
        self.assertEqual(calls[2][0][1]["price"], "3.40")

        # Verify ledger reservation consistency
        reserved_intent = self.ledger.reserve.call_args[0][0]
        self.assertEqual(reserved_intent.limit_price, 3.40)
        self.assertEqual(reserved_intent.planned_loss, 680.00)
        self.assertEqual(reserved_intent.maximum_loss, 680.00)
        self.assertEqual(reserved_intent.expected_net_profit, 154.00)

        # Verify post-review ledger recording with snapped=True
        post_review_records = [
            c[0][2] for c in self.ledger.record.call_args_list
            if "decision:post_review:" in c[0][0]
        ]
        self.assertTrue(len(post_review_records) >= 1)
        self.assertTrue(post_review_records[0].get("snapped"))

    def test_execution_maker_sell_ceil_snapping(self):
        """
        Stress: Maker sell order (closing long call) submitted at $3.42 on single-stock.
        Broker returns tick check warning.
        Verifies:
        - Snapped limit price becomes $3.45 (ceil mode, guaranteeing ask floor is never undersold).
        - Payload price is '3.45'.
        """
        self.broker.call.side_effect = [
            {"order_checks": {"price_tick": "Price 3.42 must be increment of 0.05"}},
            {"order_checks": {}},
            {"order": {"id": "ord_sell_ceil_1", "state": "submitted"}}
        ]

        acct = dict(self.account)
        acct["option_positions"] = {"c_aapl_220": {"quantity": 2.0, "side": "long"}}

        intent = OrderIntent(
            ref_id="intent_sell_ceil_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="AAPL",
            side="sell",
            quantity=2.0,
            limit_price=3.42,
            effect="close",
            strategy_id="l2_long_call_exit",
            model_version="momentum_baseline",
            direction="credit",
            generated_at=self.gen_iso,
            expires_at=self.exp_iso,
            legs=({"option_id": "c_aapl_220", "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
            quote={
                "symbol": "AAPL",
                "bid": 3.35,
                "ask": 3.45,
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now_iso,
                "received_at": self.now_iso,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
            }
        )

        res = self.service.submit(intent, acct)
        self.assertEqual(res["state"], "submitted")

        calls = self.broker.call.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1][0][1]["price"], "3.45")  # Ceil snapped!
        self.assertEqual(calls[2][0][1]["price"], "3.45")

    def test_execution_already_aligned_price_bypasses_snapping(self):
        """
        Stress: Order submitted on an exact valid tick ($3.40).
        Broker review clears immediately with no tick warning.
        Verifies: Exactly 1 review call, 0 snaps, 1 place call.
        """
        self.broker.call.side_effect = [
            {"order_checks": {}},
            {"order": {"id": "ord_aligned_1", "state": "submitted"}}
        ]

        intent = OrderIntent(
            ref_id="intent_aligned_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="AAPL",
            side="buy",
            quantity=1.0,
            limit_price=3.40,
            effect="open",
            strategy_id="l2_long_call",
            model_version="momentum_baseline",
            direction="debit",
            planned_loss=340.0,
            maximum_loss=340.0,
            expected_net_profit=100.0,
            generated_at=self.gen_iso,
            expires_at=self.exp_iso,
            legs=({"option_id": "c_aapl_220", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            quote={
                "symbol": "AAPL",
                "bid": 3.35,
                "ask": 3.45,
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now_iso,
                "received_at": self.now_iso,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
            }
        )

        res = self.service.submit(intent, self.account)
        self.assertEqual(res["state"], "submitted")

        calls = self.broker.call.call_args_list
        self.assertEqual(len(calls), 2)  # 1 review + 1 place
        self.assertEqual(calls[0][0][0], "review_option_order")
        self.assertEqual(calls[0][0][1]["price"], "3.40")
        self.assertEqual(calls[1][0][0], "place_option_order")
        self.assertEqual(calls[1][0][1]["price"], "3.40")

    def test_execution_cash_secured_put_collateral_invariant(self):
        """
        Stress: CSP sell order at non-tick limit price ($1.42).
        Strike is $5.00, collateral required is $500.00.
        Broker review returns tick check warning on standard chain ($0.05 tick).
        Limit price snaps up via ceil to $1.45.
        Invariant: planned_loss remains strictly $500.00 (strike collateral is NOT altered by premium).
        """
        self.broker.call.side_effect = [
            {"order_checks": {"increment": "Must be increment of 0.05"}},
            {"order_checks": {}},
            {"order": {"id": "ord_csp_1", "state": "submitted"}}
        ]

        intent = OrderIntent(
            ref_id="intent_csp_snap_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SOFI",
            side="sell",
            quantity=1.0,
            limit_price=1.42,
            effect="open",
            strategy_id="l2_cash_secured_put",
            model_version="momentum_baseline",
            direction="credit",
            planned_loss=500.0,
            maximum_loss=500.0,
            expected_net_profit=50.0,
            generated_at=self.gen_iso,
            expires_at=self.exp_iso,
            legs=({"option_id": "p_sofi_5", "side": "sell", "position_effect": "open", "ratio_quantity": 1},),
            quote={
                "symbol": "SOFI",
                "strike": 5.0,
                "bid": 1.40,
                "ask": 1.45,
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now_iso,
                "received_at": self.now_iso,
                "min_ticks": {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
            }
        )

        self.ledger.model.return_value = self._auth_option_model("l2_cash_secured_put")
        res = self.service.submit(intent, self.account)
        self.assertEqual(res["state"], "submitted")

        # Invariant: Planned loss for CSP remains exactly $500 collateral!
        reserved_intent = self.ledger.reserve.call_args[0][0]
        self.assertEqual(reserved_intent.limit_price, 1.45)  # Ceil snapped
        self.assertEqual(reserved_intent.planned_loss, 500.0)
        self.assertEqual(reserved_intent.maximum_loss, 500.0)

    def test_execution_covered_call_planned_loss_zero_invariant(self):
        """
        Stress: Covered call sell order at non-tick price ($1.42).
        Account holds 100 settled AAPL shares.
        Broker returns tick check warning.
        Snaps to ceil $1.45.
        Invariant: planned_loss remains strictly 0.0 post-snap.
        """
        self.broker.call.side_effect = [
            {"order_checks": {"increment": "Must be increment of 0.05"}},
            {"order_checks": {}},
            {"order": {"id": "ord_cc_1", "state": "submitted"}}
        ]

        acct = dict(self.account)
        acct["positions"] = {"AAPL": {"quantity": 100.0, "cost_basis": 220.0}}

        intent = OrderIntent(
            ref_id="intent_cc_snap_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="AAPL",
            side="sell",
            quantity=1.0,
            limit_price=1.42,
            effect="open",
            strategy_id="l2_covered_call",
            model_version="momentum_baseline",
            direction="credit",
            planned_loss=0.0,
            maximum_loss=0.0,
            expected_net_profit=50.0,
            generated_at=self.gen_iso,
            expires_at=self.exp_iso,
            legs=({"option_id": "c_aapl_230", "side": "sell", "position_effect": "open", "ratio_quantity": 1},),
            quote={
                "symbol": "AAPL",
                "bid": 1.40,
                "ask": 1.45,
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now_iso,
                "received_at": self.now_iso,
                "min_ticks": {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
            }
        )

        self.ledger.model.return_value = self._auth_option_model("l2_covered_call")
        res = self.service.submit(intent, acct)
        self.assertEqual(res["state"], "submitted")

        reserved_intent = self.ledger.reserve.call_args[0][0]
        self.assertEqual(reserved_intent.limit_price, 1.45)
        self.assertEqual(reserved_intent.planned_loss, 0.0)
        self.assertEqual(reserved_intent.maximum_loss, 0.0)

    def test_execution_non_tick_warning_blocks_immediately(self):
        """
        Stress: Broker review returns non-tick warning (e.g. buying power error).
        Execution must fail closed immediately without attempting price snapping.
        """
        self.broker.call.side_effect = [
            {"order_checks": {"buying_power": "Account does not have sufficient buying power"}}
        ]

        intent = OrderIntent(
            ref_id="intent_nontick_err_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="AAPL",
            side="buy",
            quantity=2.0,
            limit_price=3.42,
            effect="open",
            strategy_id="l2_long_call",
            model_version="momentum_baseline",
            direction="debit",
            planned_loss=684.0,
            maximum_loss=684.0,
            expected_net_profit=150.0,
            generated_at=self.gen_iso,
            expires_at=self.exp_iso,
            legs=({"option_id": "c_aapl_220", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            quote={
                "symbol": "AAPL",
                "bid": 3.35,
                "ask": 3.45,
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now_iso,
                "received_at": self.now_iso
            }
        )

        res = self.service.submit(intent, self.account)
        self.assertEqual(res["state"], "blocked")
        self.assertIn("Broker review did not explicitly clear order", res["reason"])
        # Only 1 review call was made, no place_option_order call
        self.assertEqual(len(self.broker.call.call_args_list), 1)

    def test_execution_persistent_tick_warning_blocks_safely(self):
        """
        Stress: Broker returns tick check warning on 1st review, and continues to return warning on 2nd review.
        Execution must fail closed and block rather than submitting an unvalidated order.
        """
        self.broker.call.side_effect = [
            {"order_checks": {"tick_size": "Increment error"}},
            {"order_checks": {"tick_size": "Still invalid increment"}}
        ]

        intent = OrderIntent(
            ref_id="intent_persistent_err_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="AAPL",
            side="buy",
            quantity=2.0,
            limit_price=3.42,
            effect="open",
            strategy_id="l2_long_call",
            model_version="momentum_baseline",
            direction="debit",
            planned_loss=684.0,
            maximum_loss=684.0,
            expected_net_profit=150.0,
            generated_at=self.gen_iso,
            expires_at=self.exp_iso,
            legs=({"option_id": "c_aapl_220", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            quote={
                "symbol": "AAPL",
                "bid": 3.35,
                "ask": 3.45,
                "source": "robinhood",
                "synthetic": False,
                "observed_at": self.now_iso,
                "received_at": self.now_iso,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
            }
        )

        res = self.service.submit(intent, self.account)
        self.assertEqual(res["state"], "blocked")
        self.assertIn("Broker review did not explicitly clear order", res["reason"])
        # Exactly 2 review calls, place_option_order NEVER called
        self.assertEqual(len(self.broker.call.call_args_list), 2)
        self.assertEqual(self.broker.call.call_args_list[0][0][0], "review_option_order")
        self.assertEqual(self.broker.call.call_args_list[1][0][0], "review_option_order")

    def test_execution_payload_strict_robinhood_mcp_schema(self):
        """
        Stress: Verify ExecutionService.payload strictly conforms to Robinhood MCP place_option_order.json.
        Prohibited fields: chain_symbol, underlying_type, symbol.
        Required fields: account_number, type, quantity (integer string), price (2-decimal string), direction, legs.
        """
        intent = OrderIntent(
            ref_id="test_schema_strictness_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="NVDA",
            side="buy",
            quantity=3.0,
            limit_price=4.50,
            effect="open",
            strategy_id="l2_long_call",
            direction="debit",
            legs=({"option_id": "c_nvda_140", "side": "buy", "position_effect": "open", "ratio_quantity": 1},)
        )

        payload = self.service.payload(intent)

        # Prohibited fields: MUST NOT be present
        self.assertNotIn("chain_symbol", payload)
        self.assertNotIn("underlying_type", payload)
        self.assertNotIn("symbol", payload)

        # Compliant fields
        self.assertEqual(payload["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertEqual(payload["type"], "limit")
        self.assertEqual(payload["time_in_force"], "gfd")
        self.assertEqual(payload["quantity"], "3")  # Integer string
        self.assertEqual(payload["price"], "4.50")  # 2-decimal string
        self.assertEqual(payload["direction"], "debit")
        self.assertEqual(len(payload["legs"]), 1)
        self.assertEqual(payload["legs"][0]["option_id"], "c_nvda_140")


if __name__ == "__main__":
    unittest.main()
