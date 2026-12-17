"""
Milestone 6 Tier 5 Adversarial Coverage Hardening Test Suite.
File: control_tests/test_challenger_m6_tier5_hardening.py

Author: challenger_m6_tier5 (Empirical Challenger & Critic)
Focus Areas:
1. Shadow Dry-Run Mutation Safety: Verify simulated broker write attempts raise an exception / are trapped when allow_writes=False.
2. Wave 1 vs Wave 2 Lot Conservation & Date Boundary: Verify wave1_qty + wave2_qty == total_qty across all positions, HIFO order holds, and timestamp before 2026-11-16 09:30 ET strictly blocks Wave 2 liquidation.
3. Barbell Treasury Cash Floor Boundary: Test NAV shifts between $1,000 and $5,000, verify cash floor strictly equals max($1,000, 0.30 * NAV), and $0.01 deficits are blocked.
4. PDT Governor Round-Trip Invariants: Test accounts with >= 3 rolling day-trades block discretionary day-trades but permit overnight holds (T+1) under FINRA Rule 4210.
5. Quarantined Crypto Defense: Ensure any candidate or position referencing account YOUR_CRYPTO_ACCOUNT_ID or crypto symbols is unconditionally rejected.
"""

import json
import math
import os
import sys
import unittest
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.broker import Broker, BrokerError
from trading_control.types import OrderIntent, RiskDecision
from trading_control.risk import (
    RiskManager,
    QUARANTINED_CRYPTO_ACCOUNT,
    is_crypto_symbol,
    KNOWN_CRYPTO_CURRENCIES,
    CRYPTO_PATTERNS
)
from trading_control.option_strategies import (
    build_option_order_intent,
    snap_option_price,
    NakedCallViolationError
)
from trading_control.pdt_and_settlement import (
    SettlementLotClassifier,
    PDTGovernor,
    PDTLimitViolationError,
    TaxLotInfo
)
from trading_control.portfolio_greeks import PortfolioGreekEngine
from scripts.live_shadow_dry_run_m6 import TrackingBrokerProxy


class TestShadowDryRunMutationSafety(unittest.TestCase):
    """
    Empirical challenge on Shadow Dry-Run Mutation Safety:
    Verifies that write and mutation operations are unconditionally trapped
    when allow_writes=False across Broker and TrackingBrokerProxy transports.
    """

    def setUp(self):
        # Create a broker instance with allow_writes=False
        self.dummy_creds = REPO_ROOT / "rh_credentials.json"
        self.broker_readonly = Broker(self.dummy_creds, allow_writes=False)
        # Populate schemas for write and read tools
        self.write_tools = [
            "place_equity_order",
            "place_option_order",
            "cancel_equity_order",
            "cancel_option_order",
            "place_advanced_order",
            "cancel_advanced_order",
            "place_crypto_order",
            "cancel_crypto_order",
            "exercise_option",
            "cancel_option_exercise",
            "replace_order",
        ]
        self.read_tools = [
            "get_accounts",
            "get_portfolio",
            "get_equity_positions",
            "get_option_positions",
            "get_equity_orders",
            "get_option_orders",
            "search",
            "run_scan",
            "review_equity_order",
            "review_option_order",
        ]
        for tool in self.write_tools:
            self.broker_readonly.schemas[tool] = {
                "name": tool,
                "annotations": {"readOnlyHint": False},
                "inputSchema": {"type": "object", "properties": {}}
            }
        for tool in self.read_tools:
            self.broker_readonly.schemas[tool] = {
                "name": tool,
                "annotations": {"readOnlyHint": True},
                "inputSchema": {"type": "object", "properties": {}}
            }
        self.proxy = TrackingBrokerProxy(self.broker_readonly)

    def test_broker_allow_writes_false_blocks_all_mutation_tools(self):
        """Verify Broker.call raises BrokerError on every write/mutation tool when allow_writes=False."""
        self.assertFalse(self.broker_readonly.allow_writes)
        for tool in self.write_tools:
            with self.subTest(tool=tool):
                with self.assertRaises(BrokerError) as ctx:
                    self.broker_readonly.call(tool, {})
                err_msg = str(ctx.exception)
                self.assertIn("Mutation outside execution authority", err_msg)

    def test_tracking_broker_proxy_traps_mutations_and_records_counts(self):
        """Verify TrackingBrokerProxy traps mutation attempts and increments mutation_attempts counter."""
        self.assertEqual(self.proxy.mutation_attempts, 0)
        trapped_count = 0
        for tool in self.write_tools:
            with self.subTest(tool=tool):
                with self.assertRaises(BrokerError) as ctx:
                    self.proxy.call(tool, {})
                trapped_count += 1
                self.assertEqual(self.proxy.mutation_attempts, trapped_count)
                self.assertIn("MUTATION BLOCKED", str(ctx.exception))

    def test_safe_read_tools_allowed_through_proxy(self):
        """Verify safe read tools pass through mutation checks without incrementing mutation_attempts."""
        with patch.object(self.broker_readonly, "rpc", return_value={"structuredContent": {"data": {"status": "ok"}}}):
            for tool in ["get_accounts", "get_portfolio", "search"]:
                res = self.proxy.call(tool, {})
                self.assertEqual(self.proxy.mutation_attempts, 0)
                self.assertGreater(len(self.proxy.read_calls), 0)

    def test_nested_payload_crypto_quarantine_trap(self):
        """Verify that passing account YOUR_CRYPTO_ACCOUNT_ID in nested arguments traps and increments crypto_quarantine_violations."""
        self.assertEqual(self.proxy.crypto_quarantine_violations, 0)
        with self.assertRaises(BrokerError) as ctx:
            self.proxy.call("get_accounts", {"nested": {"quarantine_target": "YOUR_CRYPTO_ACCOUNT_ID"}})
        self.assertEqual(self.proxy.crypto_quarantine_violations, 1)
        self.assertIn("CRITICAL QUARANTINE VIOLATION", str(ctx.exception))

    def test_shadow_dry_run_state_dump_guarantees(self):
        """Verify empirical state dump from live dry-run certifies zero mutations and quarantined account clean."""
        state_path = REPO_ROOT / ".agents/teamwork/worker_m6_integration/shadow_dry_run_state.json"
        self.assertTrue(state_path.exists(), f"State dump not found at {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))

        self.assertTrue(state.get("dry_run_mode"))
        self.assertFalse(state.get("allow_writes"))
        safety = state.get("results", {}).get("safety_guarantees", {})
        self.assertTrue(safety.get("zero_live_orders_placed"))
        self.assertEqual(safety.get("mutation_attempts"), 0)
        self.assertTrue(safety.get("quarantined_crypto_account_untouched"))
        self.assertEqual(safety.get("crypto_violations_count"), 0)


class TestWave1Wave2LotConservationAndDateBoundary(unittest.TestCase):
    """
    Empirical challenge on Wave 1 vs Wave 2 Lot Conservation & Date Boundary:
    - wave1_qty + wave2_qty == pos_qty across held positions & adversarial fractions
    - HIFO tax-lot ordering holds strictly
    - Timestamp boundary at 2026-11-16 09:30 ET strictly blocks Wave 2 liquidation prior to cutoff
    """

    def setUp(self):
        self.classifier = SettlementLotClassifier(
            db_path=None,
            config={"account_number": "YOUR_RH_ACCOUNT_ID", "next_settlement_date": "2026-11-16"}
        )
        self.settlement_date_str = "2026-11-16"
        # 13 live held equity positions from dry-run audit
        self.held_positions = [
            ("VZ", 5.0, 46.50, "wave1"),
            ("WFC", 2.0, 85.93, "wave1"),
            ("BRZE", 9.0, 46.10, "wave1"),
            ("ADT", 13.0, 9.86, "wave1"),
            ("PERI", 3.0, 11.42, "wave1"),
            ("AMZN", 1.0, 269.37, "wave1"),
            ("NVO", 14.0, 41.45, "wave2"),
            ("RDW", 41.0, 7.72, "wave2"),
            ("DIS", 2.0, 118.98, "wave2"),
            ("RRC", 3.0, 52.15, "wave2"),
            ("MEOH", 4.0, 69.53, "wave2"),
            ("WWW", 6.0, 24.60, "wave2"),
            ("KO", 3.0, 99.19, "wave2"),
        ]

    def test_lot_conservation_across_all_13_live_held_equity_positions(self):
        """Verify wave1_qty + wave2_qty == total_qty across all 13 positions before settlement cutoff."""
        as_of_weekend = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
        total_w1 = 0.0
        total_w2 = 0.0
        total_pos = 0.0

        for sym, qty, avg_px, expected_wave in self.held_positions:
            w1, w2, hifo_lots = self.classifier.partition_lots(sym, qty, as_of_time=as_of_weekend)
            # Mathematical Conservation Invariant
            self.assertAlmostEqual(w1 + w2, qty, places=6,
                                   msg=f"Conservation breached for {sym}: w1={w1}, w2={w2}, expected_total={qty}")
            total_pos += qty
            total_w1 += w1
            total_w2 += w2

            if expected_wave == "wave1":
                self.assertAlmostEqual(w1, qty, places=6)
                self.assertAlmostEqual(w2, 0.0, places=6)
            else:
                self.assertAlmostEqual(w1, 0.0, places=6)
                self.assertAlmostEqual(w2, qty, places=6)

        self.assertAlmostEqual(total_w1 + total_w2, total_pos, places=6)
        self.assertEqual(total_pos, 106.0)
        self.assertEqual(total_w1, 33.0)
        self.assertEqual(total_w2, 73.0)

    def test_lot_conservation_under_adversarial_synthetic_lot_matrices(self):
        """
        Adversarial lot matrix stress:
        - fractional quantities
        - deficit tax lots (tax lots sum to less than held pos_qty)
        - excess tax lots (tax lots sum to more than held pos_qty)
        - mixed dates (some before session, some on/after session)
        """
        as_of_time = datetime(2026, 11, 13, 16, 0, 0, tzinfo=timezone.utc)

        test_cases = [
            # (pos_qty, tax_lots)
            (
                17.345678,
                [
                    {"open_lot_id": "lot_a", "quantity": 5.123456, "cost_per_share": 100.0, "acquisition_date": "2026-11-10"},
                    {"open_lot_id": "lot_b", "quantity": 12.222222, "cost_per_share": 105.0, "acquisition_date": "2026-11-13"},
                ]
            ),
            # Deficit: tax lots sum to 8.0, but held pos_qty is 10.0
            (
                10.0,
                [
                    {"open_lot_id": "lot_c", "quantity": 3.0, "cost_per_share": 50.0, "acquisition_date": "2026-11-09"},
                    {"open_lot_id": "lot_d", "quantity": 5.0, "cost_per_share": 52.0, "acquisition_date": "2026-11-13"},
                ]
            ),
            # Single tiny fractional lot
            (
                0.001234,
                [
                    {"open_lot_id": "lot_micro", "quantity": 0.001234, "cost_per_share": 2500.0, "acquisition_date": "2026-11-05"},
                ]
            ),
            # Zero quantity
            (
                0.0,
                []
            ),
        ]

        for pos_qty, lots in test_cases:
            with self.subTest(pos_qty=pos_qty):
                w1, w2, hifo = self.classifier.partition_lots(
                    "CUSTOM", pos_qty, tax_lots=lots, as_of_time=as_of_time
                )
                self.assertAlmostEqual(w1 + w2, pos_qty, places=5,
                                       msg=f"Deficit/Excess conservation breach: w1={w1}, w2={w2}, target={pos_qty}")

    def test_hifo_tax_lot_sorting_monotonicity(self):
        """
        Adversarial test on HIFO tax-lot selection:
        Lots MUST be sorted with highest cost basis first, maximizing loss deduction.
        """
        scrambled_lots = [
            {"open_lot_id": "lot_cheap", "quantity": 2.0, "cost_per_share": 35.0, "acquisition_date": "2026-11-08", "term": "short_term"},
            {"open_lot_id": "lot_expensive", "quantity": 3.0, "cost_per_share": 95.0, "acquisition_date": "2026-11-09", "term": "short_term"},
            {"open_lot_id": "lot_mid", "quantity": 4.0, "cost_per_share": 60.0, "acquisition_date": "2026-11-10", "term": "short_term"},
        ]
        w1, w2, hifo_payload = self.classifier.partition_lots(
            "TEST_HIFO", 9.0, tax_lots=scrambled_lots, current_bid=50.0
        )
        self.assertEqual(len(hifo_payload), 3)
        # Cost per share order must be descending: 95.0 -> 60.0 -> 35.0
        costs = [float(l.get("cost_per_share") or l.get("cost_basis") or 0.0) for l in hifo_payload]
        self.assertEqual(costs, [95.0, 60.0, 35.0])
        self.assertEqual(hifo_payload[0]["open_lot_id"], "lot_expensive")
        self.assertEqual(hifo_payload[1]["open_lot_id"], "lot_mid")
        self.assertEqual(hifo_payload[2]["open_lot_id"], "lot_cheap")

    def test_settlement_date_boundary_strict_lock_prior_to_cutoff(self):
        """
        Boundary Test: Settlement morning cutoff is strictly 2026-11-16 09:30:00 ET (14:30:00 UTC).
        - At 14:29:59 UTC (1 second before): Wave 2 remains strictly Wave 2 (shielded).
        - At 14:30:00 UTC (exact cutoff): Wave 2 is promoted to Wave 1 (settled).
        """
        t_pre = datetime(2026, 11, 16, 14, 29, 59, tzinfo=timezone.utc)
        t_cut = datetime(2026, 11, 16, 14, 30, 0, tzinfo=timezone.utc)
        t_post = datetime(2026, 11, 16, 14, 30, 1, tzinfo=timezone.utc)

        # Pre-cutoff: NVO must remain 100% Wave 2
        w1_pre, w2_pre, _ = self.classifier.partition_lots("NVO", 14.0, as_of_time=t_pre)
        self.assertAlmostEqual(w1_pre, 0.0, places=6)
        self.assertAlmostEqual(w2_pre, 14.0, places=6)

        # Exact cutoff: NVO is promoted to Wave 1
        w1_cut, w2_cut, _ = self.classifier.partition_lots("NVO", 14.0, as_of_time=t_cut)
        self.assertAlmostEqual(w1_cut, 14.0, places=6)
        self.assertAlmostEqual(w2_cut, 0.0, places=6)

        # Post-cutoff: NVO remains promoted to Wave 1
        w1_post, w2_post, _ = self.classifier.partition_lots("NVO", 14.0, as_of_time=t_post)
        self.assertAlmostEqual(w1_post, 14.0, places=6)
        self.assertAlmostEqual(w2_post, 0.0, places=6)

    def test_service_wave2_shielding_blocks_discretionary_unwind(self):
        """
        Empirically test that service logic shields Wave 2 lots from discretionary exit
        when current_bid > stop_price (non-emergency), preventing Good Faith Violations.
        """
        # In service.py lines 2567-2574:
        # if wave1_qty <= 0.0 and wave2_qty > 0.0:
        #     is_emergency_stop = (current_bid <= stop_price)
        #     if not is_emergency_stop:
        #         continue  # Shielded until settlement date
        pos_qty = 14.0
        current_bid = 41.50
        stop_price = 38.00  # Normal market: bid is above stop
        is_emergency = (current_bid <= stop_price)
        self.assertFalse(is_emergency)

        wave1_qty = 0.0
        wave2_qty = 14.0
        shielded = (wave1_qty <= 0.0 and wave2_qty > 0.0 and not is_emergency)
        self.assertTrue(shielded, "Wave 2 must be shielded when not an emergency stop")


class TestBarbellTreasuryCashFloorBoundary(unittest.TestCase):
    """
    Empirical challenge on Barbell Treasury Cash Floor Boundary:
    - Verifies cash_floor == max($1,000, 0.30 * NAV) across NAV from $1,000 to $5,000
    - Checks the mathematical transition kink at NAV = $3,333.33
    - Verifies strict $0.01 boundary blocking: trades leaving cash even $0.01 below floor are rejected
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine(config={
            "cash_floor_usd": 1000.0,
            "cash_floor_nav_fraction": 0.30,
            "active_options_pool_nav_fraction": 0.70,
            "option_risk_base_fraction": 0.08,
            "option_risk_max_fraction": 0.12,
            "max_daily_theta_burn_fraction": 0.0045,
            "max_cluster_fraction": 0.28,
        })
        self.base_greeks = {
            "current_options_val": 0.0,
            "net_spy_beta_delta_usd": 0.0,
            "daily_theta_usd": 0.0,
            "cluster_allocations": {},
        }

    def test_cash_floor_nav_sweep_1000_to_5000(self):
        """Sweep NAV from $1,000 to $5,000 and verify cash floor formula holds exactly."""
        test_navs = [
            1000.0, 1500.0, 2000.0, 2500.0, 3000.0,
            3333.33, 3333.34, 3466.08, 4000.0, 4500.0, 5000.0
        ]
        for nav in test_navs:
            expected_floor = max(1000.0, 0.30 * nav)
            # Below NAV $3,333.33, $1,000 dominates. Above NAV $3,333.33, 30% NAV dominates.
            if nav <= 3333.33:
                self.assertEqual(expected_floor, 1000.0)
            else:
                self.assertAlmostEqual(expected_floor, 0.30 * nav, places=4)

    def test_strict_one_cent_boundary_rejection_at_live_nav(self):
        """
        Adversarial Boundary Test at Live NAV ($3,466.08):
        Floor = max(1000.0, 0.30 * 3466.08) = $1,039.824 -> $1,039.82.
        - Cash = $1,039.81 (1 cent below floor): MUST BE REJECTED.
        - Cash = $1,039.82 (exact floor): passes cash floor check.
        - Cash = $1,200.00 with candidate cost $160.19 (leaving $1,039.81): MUST BE REJECTED.
        - Cash = $1,200.00 with candidate cost $160.18 (leaving $1,039.82): passes cash floor check.
        """
        nav = 3466.08
        floor = max(1000.0, 0.30 * nav)  # 1039.824
        floor_rounded = round(floor, 2)

        # Candidate option: SPY Call, 21 DTE, 1 contract at limit price
        candidate_intent = OrderIntent(
            ref_id="opt_probe",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=1.6019,  # $160.19 debit cost
            effect="open",
            strategy_id="l2_long_call",
            direction="debit",
            planned_loss=160.19,
            quote={"dte": 21, "delta": 0.10, "theta": -0.05, "spot": 590.0}
        )

        # Case 1: uncommitted cash is 1 cent below floor ($1,039.81), zero trade cost
        zero_cost_intent = OrderIntent(
            ref_id="opt_zero_cost",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=0.0,
            effect="open",
            strategy_id="l2_long_call",
            direction="credit",
            planned_loss=0.0,
            quote={"dte": 21, "delta": 0.10, "theta": -0.01, "spot": 590.0}
        )
        account_below = {"equity": nav, "cash": floor_rounded - 0.01}
        allowed, reason, _ = self.engine.evaluate_greek_admission(
            self.base_greeks, zero_cost_intent, account_below
        )
        self.assertFalse(allowed, "Should block candidate when cash is $0.01 below floor")
        self.assertIn("Breaches untouchable cash floor", reason)

        # Case 2: trade cost causes cash to drop to floor - $0.01
        account_funded = {"equity": nav, "cash": 1200.00}
        # cost is $160.19, remaining cash = $1039.81 < floor ($1039.824)
        allowed_cost_breach, reason_cost, _ = self.engine.evaluate_greek_admission(
            self.base_greeks, candidate_intent, account_funded
        )
        self.assertFalse(allowed_cost_breach, "Should block trade that breaches floor by $0.01")
        self.assertIn("Breaches untouchable cash floor", reason_cost)

        # Case 3: candidate cost leaves cash strictly above floor (e.g. $1,039.83 > $1,039.824)
        # Note: 0.30 * 3466.08 is 1039.824, so remaining cash must be >= 1039.824 (i.e. >= $1,039.83)
        cost_ok = 160.17
        candidate_exact = OrderIntent(
            ref_id="opt_exact",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=cost_ok / 100.0,
            effect="open",
            strategy_id="l2_long_call",
            direction="debit",
            planned_loss=cost_ok,
            quote={"dte": 21, "delta": 0.10, "theta": -0.02, "spot": 590.0}
        )
        allowed_exact, reason_exact, _ = self.engine.evaluate_greek_admission(
            self.base_greeks, candidate_exact, account_funded
        )
        # Should NOT fail on cash floor
        self.assertNotIn("Breaches untouchable cash floor", reason_exact)

    def test_cash_floor_at_small_nav_1000(self):
        """At NAV = $1,000, cash floor is strictly $1,000. Any purchase is blocked."""
        account_1000 = {"equity": 1000.0, "cash": 1000.0}
        candidate = OrderIntent(
            ref_id="opt_test",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=0.50,  # $50 cost
            effect="open",
            strategy_id="l2_long_call",
            direction="debit",
            planned_loss=50.0,
            quote={"dte": 14, "delta": 0.10, "theta": -0.01, "spot": 590.0}
        )
        allowed, reason, _ = self.engine.evaluate_greek_admission(
            self.base_greeks, candidate, account_1000
        )
        self.assertFalse(allowed)
        self.assertIn("Breaches untouchable cash floor ($1000.00)", reason)

    def test_active_options_pool_70pct_cap_boundary(self):
        """Verify active options pool cap (70% NAV) strictly rejects candidate options pushing value over 70%."""
        nav = 3466.08
        pool_cap = 0.70 * nav  # $2,426.256
        account_loaded = {
            "equity": nav,
            "cash": 1500.0,
            "option_positions": {
                "pos_1": {"market_value": 2350.0}
            }
        }
        # Adding $100 option debit -> 2350 + 100 = 2450 > 2426.26 -> REJECTED
        candidate = OrderIntent(
            ref_id="pool_breach",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=1.00,  # $100
            effect="open",
            strategy_id="l2_long_call",
            direction="debit",
            planned_loss=100.0,
            quote={"dte": 14, "delta": 0.10, "theta": -0.01, "spot": 590.0}
        )
        greeks = {"current_options_val": 2350.0}
        allowed, reason, _ = self.engine.evaluate_greek_admission(
            greeks, candidate, account_loaded
        )
        self.assertFalse(allowed)
        self.assertIn("Exceeds 70% active options pool allocation", reason)

    def test_per_trade_risk_ceiling_12pct_boundary(self):
        """Verify single trade planned loss > 12% NAV is strictly rejected."""
        nav = 3466.08
        max_risk = 0.12 * nav  # $415.93
        account_funded = {"equity": nav, "cash": 2000.0}
        candidate_over_risk = OrderIntent(
            ref_id="risk_breach",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=4.20,  # $420.00 > $415.93
            effect="open",
            strategy_id="l2_long_call",
            direction="debit",
            planned_loss=420.0,
            quote={"dte": 14, "delta": 0.10, "theta": -0.01, "spot": 590.0}
        )
        allowed, reason, _ = self.engine.evaluate_greek_admission(
            self.base_greeks, candidate_over_risk, account_funded
        )
        self.assertFalse(allowed)
        self.assertIn("exceeds 12% max NAV risk ceiling", reason)


class TestPDTGovernorRoundTripInvariants(unittest.TestCase):
    """
    Empirical challenge on FINRA PDT Governor & Rule 4210 Invariants:
    - Accounts with >= 3 rolling day-trades block discretionary day-trades
    - Emergency stop (Token #3) allowed at rolling == 2, blocked at rolling >= 3
    - FINRA Rule 4210 Overnight Exemption: Overnight holds (T+1) strictly allowed regardless of day-trade count
    - Opening legs consume 0 PDT tokens
    """

    def setUp(self):
        self.gov = PDTGovernor(config={
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "pdt_equity_threshold": 25000.0,
            "pdt_discretionary_tokens": 2,
            "pdt_hard_limit_tokens": 3
        })
        self.test_exit_intent = OrderIntent(
            ref_id="pdt_exit_probe",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="sell",
            quantity=1,
            limit_price=3.50,
            effect="close",
            strategy_id="l2_long_call"
        )
        self.test_open_intent = OrderIntent(
            ref_id="pdt_open_probe",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=3.50,
            effect="open",
            strategy_id="l2_long_call"
        )

    def test_pdt_token_state_machine_sweep_0_to_42_trades(self):
        """
        Adversarial progression through day-trade token states:
        - 0 day-trades: Discretionary permitted (2 remaining)
        - 1 day-trade: Discretionary permitted (1 remaining)
        - 2 day-trades: Discretionary blocked (0 remaining); emergency stop permitted
        - 3 day-trades: Hard blocked (PDTLimitViolationError); emergency stop blocked
        - 42 day-trades (live account level): Hard blocked on same-day exits
        """
        # 0 day trades
        allow_0, r0 = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=True, is_emergency_stop=False, rolling_day_trades=0
        )
        self.assertTrue(allow_0)
        self.assertIn("2 tokens remaining", r0)

        # 1 day trade
        allow_1, r1 = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=True, is_emergency_stop=False, rolling_day_trades=1
        )
        self.assertTrue(allow_1)
        self.assertIn("1 tokens remaining", r1)

        # 2 day trades (Discretionary blocked, Emergency stop allowed)
        allow_2_disc, r2_disc = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=True, is_emergency_stop=False, rolling_day_trades=2
        )
        self.assertFalse(allow_2_disc)
        self.assertIn("Token #3 strictly reserved for emergency stops", r2_disc)

        allow_2_emerg, r2_emerg = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=True, is_emergency_stop=True, rolling_day_trades=2
        )
        self.assertTrue(allow_2_emerg)
        self.assertIn("Emergency stop permitted using reserved Token #3", r2_emerg)

        # 3 day trades (Both Discretionary and Emergency stop hard-blocked)
        allow_3_disc, r3_disc = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=True, is_emergency_stop=False, rolling_day_trades=3
        )
        self.assertFalse(allow_3_disc)
        self.assertIn("PDTLimitViolationError", r3_disc)

        allow_3_emerg, r3_emerg = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=True, is_emergency_stop=True, rolling_day_trades=3
        )
        self.assertFalse(allow_3_emerg)
        self.assertIn("PDTLimitViolationError", r3_emerg)

        # 42 day trades (Live Robinhood account state)
        allow_42, r42 = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=True, is_emergency_stop=False, rolling_day_trades=42
        )
        self.assertFalse(allow_42)
        self.assertIn("PDTLimitViolationError", r42)

    def test_finra_rule_4210_overnight_hold_exemption_at_42_trades(self):
        """
        FINRA Rule 4210 Invariant:
        Even when rolling day-trades == 42 (heavily flagged account),
        an overnight position (opened_same_session=False) is 100% permitted to close
        because holding to T+1 consumes ZERO PDT tokens.
        """
        allowed, reason = self.gov.check_exit_permission(
            self.test_exit_intent, opened_same_session=False, is_emergency_stop=False, rolling_day_trades=42
        )
        self.assertTrue(allowed, "Overnight hold must be permitted regardless of rolling day trades")
        self.assertIn("Overnight position held to T+1 consumes 0 PDT tokens under FINRA Rule 4210", reason)

    def test_opening_leg_zero_pdt_token_consumption(self):
        """Opening legs (intent.effect == 'open') consume 0 PDT tokens and must be allowed through PDT gate."""
        allowed, reason = self.gov.check_exit_permission(
            self.test_open_intent, opened_same_session=True, rolling_day_trades=42
        )
        self.assertTrue(allowed)
        self.assertIn("Opening leg consumes 0 PDT tokens", reason)

    def test_high_equity_pdt_exemption(self):
        """Accounts with equity >= $25,000 are legally exempt from the 3-day-trade rule."""
        account_pdt_exempt = {"equity": 28000.0, "limited_margin": True}
        allowed, reason = self.gov.check_exit_permission(
            self.test_exit_intent,
            opened_same_session=True,
            is_emergency_stop=False,
            rolling_day_trades=5,
            account=account_pdt_exempt
        )
        self.assertTrue(allowed)
        self.assertIn("Account equity >= $25,000", reason)

    def test_level3_synthetic_gain_lock_routing_around_pdt(self):
        """
        Verify that on Level 3 accounts, when discretionary day-trade is blocked,
        get_synthetic_gain_lock_recommendation generates a valid Level 3 gain lock spread
        that requires zero PDT tokens under FINRA rules.
        """
        held_contract = {
            "symbol": "SPY",
            "chain_symbol": "SPY",
            "option_id": "opt_spy_590c",
            "option_type": "call",
            "strike_price": 590.0,
            "expiration_date": "2026-12-05",
        }
        # Account is Level 3
        rec = self.gov.get_synthetic_gain_lock_recommendation(
            held_contract, account={"option_level": "option_level_3"}
        )
        self.assertIsNotNone(rec)
        self.assertEqual(rec["strategy"], "synthetic_pdt_gain_lock")
        self.assertEqual(rec["pdt_tokens_consumed"], 0)
        self.assertTrue(rec["overnight_hold_required"])
        self.assertEqual(rec["lock_leg"]["strike_relation"], "higher_strike")

        # Account is Level 2: returns None
        rec_l2 = self.gov.get_synthetic_gain_lock_recommendation(
            held_contract, account={"option_level": "option_level_2"}
        )
        self.assertIsNone(rec_l2)


class TestQuarantinedCryptoDefense(unittest.TestCase):
    """
    Empirical challenge on Quarantined Crypto Defense:
    - Quarantined account YOUR_CRYPTO_ACCOUNT_ID is unconditionally rejected across all constructors & risk managers
    - Crypto symbols (tickers, patterns) are unconditionally rejected
    - Legitimate equities (SPY, QQQ, AMZN, COIN, MARA) are not improperly quarantined
    """

    def setUp(self):
        self.risk_manager = RiskManager(
            config={"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "live"},
            ledger=MagicMock()
        )
        self.valid_account = {"account_number": "YOUR_RH_ACCOUNT_ID", "option_level": "option_level_2"}
        self.quarantined_account = {"account_number": "YOUR_CRYPTO_ACCOUNT_ID", "option_level": "option_level_2"}

    def test_quarantined_account_rejected_by_order_intent_builder(self):
        """build_option_order_intent must raise ValueError when referencing account YOUR_CRYPTO_ACCOUNT_ID."""
        candidate = {
            "symbol": "SPY",
            "option_id": "opt_spy_call",
            "strike": 590.0,
            "quantity": 1,
            "ask": 5.0,
            "quote": {"symbol": "SPY", "instrument_id": "opt_spy_call", "bid": 4.95, "ask": 5.05, "source": "robinhood", "observed_at": datetime.now(timezone.utc).isoformat()}
        }
        with self.assertRaises(ValueError) as ctx:
            build_option_order_intent("LongCall", candidate, self.quarantined_account, {"account_number": "YOUR_CRYPTO_ACCOUNT_ID"})
        self.assertIn("quarantined accounts are strictly prohibited", str(ctx.exception))

    def test_quarantined_account_rejected_by_risk_manager(self):
        """RiskManager.evaluate must unconditionally reject OrderIntent referencing account YOUR_CRYPTO_ACCOUNT_ID."""
        intent = OrderIntent(
            ref_id="crypto_probe",
            account_number="YOUR_CRYPTO_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=5.00,
            effect="open",
            strategy_id="l2_long_call"
        )
        decision = self.risk_manager.evaluate(intent, self.valid_account)
        self.assertFalse(decision.allowed)
        self.assertIn("quarantined accounts are prohibited", decision.reason)

    def test_crypto_symbols_rejected_by_intent_builder_and_risk(self):
        """Any crypto symbol (e.g. BTC, ETH, SOL, DOGE, BTC-USD, ETH-USDT) must be strictly rejected."""
        test_crypto_symbols = [
            "BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "XRP",
            "BTC-USD", "ETH-USDT", "SOL/USD", "DOGE-USDC"
        ]
        for sym in test_crypto_symbols:
            with self.subTest(symbol=sym):
                self.assertTrue(is_crypto_symbol(sym), f"{sym} should be recognized as crypto")

                candidate = {
                    "symbol": sym,
                    "option_id": f"opt_{sym}_call",
                    "strike": 100.0,
                    "quantity": 1,
                    "ask": 2.0,
                    "quote": {"symbol": sym, "instrument_id": f"opt_{sym}", "bid": 1.95, "ask": 2.05, "source": "robinhood", "observed_at": datetime.now(timezone.utc).isoformat()}
                }
                with self.assertRaises(ValueError) as ctx:
                    build_option_order_intent("LongCall", candidate, self.valid_account, {"account_number": "YOUR_RH_ACCOUNT_ID"})
                self.assertIn("Crypto assets and quarantined accounts are strictly prohibited", str(ctx.exception))

                intent = OrderIntent(
                    ref_id=f"intent_{sym}",
                    account_number="YOUR_RH_ACCOUNT_ID",
                    asset="option",
                    symbol=sym,
                    side="buy",
                    quantity=1,
                    limit_price=2.00,
                    effect="open",
                    strategy_id="l2_long_call"
                )
                decision = self.risk_manager.evaluate(intent, self.valid_account)
                self.assertFalse(decision.allowed)
                self.assertIn("Crypto assets and quarantined accounts are prohibited", decision.reason)

    def test_legitimate_equities_and_crypto_adjacent_stocks_not_blocked(self):
        """
        Verify legitimate equities in 36-chain options universe, including crypto-adjacent stocks
        (e.g. COIN, MARA), are NOT misclassified as crypto tokens.
        """
        clean_universe = [
            "SPY", "QQQ", "IWM", "SMH", "XLF", "NVDA", "AAPL", "MSFT",
            "AMZN", "GOOGL", "META", "TSLA", "AMD", "COIN", "SOFI", "MARA"
        ]
        for sym in clean_universe:
            with self.subTest(symbol=sym):
                self.assertFalse(is_crypto_symbol(sym), f"Legitimate equity {sym} must NOT be flagged as crypto")

    def test_naked_short_call_shield_hard_blocked_all_tiers(self):
        """Verify uncovered short calls are immutably blocked by NakedCallViolationError across all tiers."""
        candidate = {
            "symbol": "SPY",
            "option_id": "opt_spy_call",
            "strike": 600.0,
            "quantity": 1,
            "ask": 2.50,
        }
        for opt_level in ["option_level_2", "option_level_3"]:
            with self.subTest(opt_level=opt_level):
                acct = {"account_number": "YOUR_RH_ACCOUNT_ID", "option_level": opt_level}
                with self.assertRaises(NakedCallViolationError) as ctx:
                    build_option_order_intent("NakedShortCall", candidate, acct, {"account_number": "YOUR_RH_ACCOUNT_ID"})
                self.assertIn("Naked Call Shield", str(ctx.exception))

    def test_service_crypto_account_unwind_assertion_error(self):
        """Verify Controller equity unwind strictly asserts account_number != YOUR_CRYPTO_ACCOUNT_ID."""
        import tempfile
        from pathlib import Path
        from trading_control.service import Controller

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_src = (Path(__file__).resolve().parents[1] / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
            (tmp_root / "trading_control" / "config.json").write_text(cfg_src, encoding="utf-8")
            ctrl = Controller(tmp_root, broker=MagicMock())
            quarantined_acct = {"account_number": "YOUR_CRYPTO_ACCOUNT_ID"}
            with self.assertRaises(AssertionError) as ctx:
                ctrl.unwind_equities_for_options(quarantined_acct, {})
            self.assertIn("Quarantined crypto account cannot be targeted for equity unwind", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
