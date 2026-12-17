#!/usr/bin/env python3
"""
test_challenger_m6_empirical.py - Milestone 6 Adversarial Verification Suite.
Author: challenger_m6_1 (critic, specialist)
Date: 2026-10-12

Adversarially probes Tier 5 edge cases across:
1. Extreme, zero, and negative price and volatility inputs in GPU options pricer & harvester:
   - Black-Scholes analytical input validation (rejection of S <= 0, K <= 0, sigma < 0).
   - Zero volatility graceful handling without NaN or ZeroDivisionError.
   - Extreme moneyness (deep ITM, deep OTM) and micro-expiry (T <= 1e-7).
   - GPU Monte Carlo on RTX 4080 under hyper-volatility (sigma=5.0) and ultra-low volatility (sigma=0.001).
   - GPU FPT Harvester simulate_first_passage_times_gpu under extreme and non-positive prices/volatilities.
2. Exact boundary conditions on options order gating:
   - 09:29:59 EDT (extended_hours, closed) vs 09:30:00 EDT (regular_hours, open) vs 09:30:01 EDT.
   - 15:59:59 EDT (regular_hours, open) vs 16:00:00 EDT (extended_hours, closed) vs 16:00:01 EDT.
   - Weekend recess boundaries (Saturday, Sunday before/after 8:00 PM EDT).
3. Exact boundary conditions on 3:00 PM ET options expiration defense:
   - 14:59:59 EDT (idle, 0 actions).
   - 15:00:00 EDT (triggers closeout for 0 DTE positions).
   - 15:00:01 EDT / 15:15:00 EDT (triggers closeout for 0 DTE positions).
   - DTE > 0 positions remain untouched at 15:00 EDT.
   - Aggressive closeout price formula: max(0.01, round(mark * 0.95, 2)).
4. Off-hours spread guard at exact $0.05 vs $0.05001:
   - Off-hours spread exactly $0.05: ALLOWED (no spread guard error).
   - Off-hours spread $0.05001: REJECTED with 'Spread guard exceeded: off-hours spread exceeds $0.05'.
   - Off-hours spread $0.051: REJECTED with 'Spread guard exceeded: off-hours spread exceeds $0.05'.
   - Crossed bid/ask (ask < bid) and non-positive bid (bid <= 0): REJECTED.
   - Regular hours (allow_offhours=False): off-hours spread guard not applied.
"""

import math
import os
import sys
import unittest
from datetime import datetime, timezone, timedelta
from decimal import Decimal

# Ensure project root is in sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import torch
    HAS_REAL_TORCH = bool(
        isinstance(getattr(torch, "__version__", None), str)
        and hasattr(torch, "Tensor")
        and hasattr(torch.device("cpu"), "type")
    )
    CUDA_AVAILABLE = bool(HAS_REAL_TORCH and torch.cuda.is_available())
except Exception:
    torch = None
    HAS_REAL_TORCH = False
    CUDA_AVAILABLE = False

from Options_Trading_Campaign.gpu_options_pricer import (
    GPUOptionsPricer,
    PricingEngineConfig,
    PricingResult,
)
from engine.options_campaign_bridge import (
    Level2OptionsCampaignBridge,
    parse_et_time_fraction,
    compute_multi_modal_rank_score,
)
from engine.qlab_dynamic_capital_harvester import (
    DynamicCapitalHarvester,
)
from trading_control.risk import (
    validate_quote,
    money,
)


class TestAdversarialPricerNumericalBoundaries(unittest.TestCase):
    """Probes numerical limits and input handling in GPUOptionsPricer on RTX 4080."""

    @classmethod
    def setUpClass(cls):
        cls.pricer = GPUOptionsPricer(device="cuda" if CUDA_AVAILABLE else "cpu")
        cls.is_cuda = cls.pricer.is_cuda

    def test_analytical_bs_negative_and_zero_price_rejection(self):
        """Spot price S <= 0 and Strike price K <= 0 must raise ValueError gracefully."""
        # Spot S = 0.0
        with self.assertRaises(ValueError) as ctx:
            self.pricer.black_scholes_analytical(S=0.0, K=100.0, T=1.0, r=0.05, sigma=0.20)
        self.assertIn("Spot price S must be positive", str(ctx.exception))

        # Spot S = -10.0
        with self.assertRaises(ValueError) as ctx:
            self.pricer.black_scholes_analytical(S=-10.0, K=100.0, T=1.0, r=0.05, sigma=0.20)
        self.assertIn("Spot price S must be positive", str(ctx.exception))

        # Strike K = 0.0
        with self.assertRaises(ValueError) as ctx:
            self.pricer.black_scholes_analytical(S=100.0, K=0.0, T=1.0, r=0.05, sigma=0.20)
        self.assertIn("Strike price K must be positive", str(ctx.exception))

        # Strike K = -50.0
        with self.assertRaises(ValueError) as ctx:
            self.pricer.black_scholes_analytical(S=100.0, K=-50.0, T=1.0, r=0.05, sigma=0.20)
        self.assertIn("Strike price K must be positive", str(ctx.exception))

    def test_analytical_bs_negative_volatility_rejection(self):
        """Volatility sigma < 0 must raise ValueError gracefully."""
        with self.assertRaises(ValueError) as ctx:
            self.pricer.black_scholes_analytical(S=100.0, K=100.0, T=1.0, r=0.05, sigma=-0.25)
        self.assertIn("Volatility sigma must be non-negative", str(ctx.exception))

    def test_analytical_bs_zero_volatility_handling(self):
        """Zero volatility (sigma=0.0) must be handled gracefully without NaN or ZeroDivisionError."""
        # ITM Call: S=100, K=90, r=0.05, T=1.0 -> Intrinsic discounted
        price, greeks = self.pricer.black_scholes_analytical(S=100.0, K=90.0, T=1.0, r=0.05, sigma=0.0)
        self.assertFalse(math.isnan(price), "Price should not be NaN for sigma=0.0")
        self.assertFalse(math.isinf(price), "Price should not be Inf for sigma=0.0")
        self.assertGreater(price, 0.0)
        for k, v in greeks.items():
            self.assertFalse(math.isnan(v), f"Greek {k} should not be NaN for sigma=0.0")

    def test_analytical_bs_extreme_moneyness(self):
        """Deep ITM (S/K = 1000) and deep OTM (S/K = 0.001) must produce valid bounded outputs."""
        # Deep ITM Call
        price_itm, greeks_itm = self.pricer.black_scholes_analytical(S=10000.0, K=10.0, T=0.5, r=0.05, sigma=0.20)
        self.assertFalse(math.isnan(price_itm))
        self.assertAlmostEqual(greeks_itm["delta"], 1.0, delta=0.001)
        self.assertLess(price_itm, 10000.0)

        # Deep OTM Call
        price_otm, greeks_otm = self.pricer.black_scholes_analytical(S=10.0, K=10000.0, T=0.5, r=0.05, sigma=0.20)
        self.assertFalse(math.isnan(price_otm))
        self.assertAlmostEqual(greeks_otm["delta"], 0.0, delta=0.001)
        self.assertAlmostEqual(price_otm, 0.0, delta=0.001)

    def test_analytical_bs_micro_expiration_zero_dte(self):
        """Micro-tenor T <= 1e-7 must trigger intrinsic value fallback without division by zero."""
        price, greeks = self.pricer.black_scholes_analytical(S=105.0, K=100.0, T=0.0, r=0.05, sigma=0.25, option_type="call")
        self.assertEqual(price, 5.0)
        self.assertEqual(greeks["delta"], 1.0)
        self.assertEqual(greeks["gamma"], 0.0)
        self.assertEqual(greeks["theta"], 0.0)

        price_put, greeks_put = self.pricer.black_scholes_analytical(S=95.0, K=100.0, T=1e-8, r=0.05, sigma=0.25, option_type="put")
        self.assertEqual(price_put, 5.0)
        self.assertEqual(greeks_put["delta"], -1.0)

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU Monte Carlo")
    def test_monte_carlo_negative_and_zero_inputs_rejection(self):
        """price_monte_carlo must reject spot <= 0, strike <= 0, iv < 0 with clean ValueError."""
        with self.assertRaises(ValueError):
            self.pricer.price_monte_carlo(spot=0.0, strike=100.0, dte_years=0.1, risk_free_rate=0.05, iv=0.20, paths=10000)

        with self.assertRaises(ValueError):
            self.pricer.price_monte_carlo(spot=-50.0, strike=100.0, dte_years=0.1, risk_free_rate=0.05, iv=0.20, paths=10000)

        with self.assertRaises(ValueError):
            self.pricer.price_monte_carlo(spot=100.0, strike=0.0, dte_years=0.1, risk_free_rate=0.05, iv=0.20, paths=10000)

        with self.assertRaises(ValueError):
            self.pricer.price_monte_carlo(spot=100.0, strike=100.0, dte_years=0.1, risk_free_rate=0.05, iv=-0.30, paths=10000)

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU Monte Carlo")
    def test_monte_carlo_extreme_volatilities_on_cuda(self):
        """price_monte_carlo with sigma=0.001 and sigma=5.0 must evaluate on CUDA without NaN or crash."""
        # Ultra-low volatility (sigma=0.001)
        res_low = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.1, risk_free_rate=0.05, iv=0.001, paths=100000
        )
        self.assertFalse(math.isnan(res_low.price))
        self.assertGreaterEqual(res_low.price, 0.0)
        self.assertEqual(res_low.device, "cuda")

        # Hyper-volatility (sigma=5.0)
        res_high = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.1, risk_free_rate=0.05, iv=5.0, paths=100000
        )
        self.assertFalse(math.isnan(res_high.price))
        self.assertGreaterEqual(res_high.price, 0.0)
        self.assertLessEqual(res_high.price, 100.0)
        self.assertEqual(res_high.device, "cuda")


class TestAdversarialHarvesterNumericalBoundaries(unittest.TestCase):
    """Probes numerical limits and input handling in DynamicCapitalHarvester on RTX 4080."""

    @classmethod
    def setUpClass(cls):
        import sqlite3
        import tempfile
        import engine.qlab_dynamic_capital_harvester as dch
        cls._tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._orig_db_path = dch.DB_PATH
        cls._orig_log_path = dch.LOG_PATH
        dch.DB_PATH = os.path.join(cls._tmp_dir.name, "trading_memory.db")
        dch.LOG_PATH = os.path.join(cls._tmp_dir.name, "qlab_harvester.log")
        with sqlite3.connect(dch.DB_PATH) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS qlab_signals ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, compound_evidence_score REAL, "
                "quantum_expected_return REAL, vol_of_vol REAL, current_price REAL, "
                "bates_expected_price REAL, ising_susceptibility REAL, annualized_vol REAL, "
                "is_synthetic INTEGER DEFAULT 0, timestamp TEXT)"
            )
            conn.commit()
        cls.harvester = DynamicCapitalHarvester()
        cls.device = cls.harvester.device

    @classmethod
    def tearDownClass(cls):
        import engine.qlab_dynamic_capital_harvester as dch
        dch.DB_PATH = cls._orig_db_path
        dch.LOG_PATH = cls._orig_log_path
        try:
            cls._tmp_dir.cleanup()
        except Exception:
            pass

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU Harvester FPT")
    def test_fpt_gpu_extreme_prices_and_vols(self):
        """simulate_first_passage_times_gpu handles extreme prices ($0.001 to $100,000) and vols (0.001 to 5.0)."""
        prices = torch.tensor([0.001, 100000.0, 50.0, 100.0], device=self.device, dtype=torch.float32)
        targets = torch.tensor([0.002, 120000.0, 60.0, 150.0], device=self.device, dtype=torch.float32)
        drifts = torch.tensor([0.15, 0.15, -0.5, 2.0], device=self.device, dtype=torch.float32)
        vols = torch.tensor([0.001, 5.0, 0.2, 0.8], device=self.device, dtype=torch.float32)

        hit_prob, exp_time = self.harvester.simulate_first_passage_times_gpu(
            prices=prices, drifts=drifts, vols=vols, targets=targets, num_paths=50000
        )
        self.assertFalse(torch.isnan(hit_prob).any().item(), "hit_prob contains NaN")
        self.assertFalse(torch.isnan(exp_time).any().item(), "exp_time contains NaN")
        self.assertTrue((hit_prob >= 0.0).all().item())
        self.assertTrue((hit_prob <= 1.0).all().item())
        self.assertTrue((exp_time >= 0.0).all().item())

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU Harvester FPT")
    def test_fpt_gpu_non_positive_inputs_stability(self):
        """simulate_first_passage_times_gpu handles zero and negative prices/vols without CUDA crash or NaN."""
        # Non-positive prices: 0.0 and -10.0
        prices = torch.tensor([0.0, -10.0], device=self.device, dtype=torch.float32)
        targets = torch.tensor([10.0, 10.0], device=self.device, dtype=torch.float32)
        drifts = torch.tensor([0.15, 0.15], device=self.device, dtype=torch.float32)
        vols = torch.tensor([0.20, 0.20], device=self.device, dtype=torch.float32)

        hit_prob, exp_time = self.harvester.simulate_first_passage_times_gpu(
            prices=prices, drifts=drifts, vols=vols, targets=targets, num_paths=10000
        )
        self.assertFalse(torch.isnan(hit_prob).any().item())
        self.assertFalse(torch.isnan(exp_time).any().item())
        self.assertEqual(hit_prob[0].item(), 0.0)
        self.assertEqual(hit_prob[1].item(), 0.0)

        # Zero and negative volatilities: 0.0 and -0.20
        prices_pos = torch.tensor([50.0, 50.0], device=self.device, dtype=torch.float32)
        targets_pos = torch.tensor([60.0, 60.0], device=self.device, dtype=torch.float32)
        vols_zero_neg = torch.tensor([0.0, -0.20], device=self.device, dtype=torch.float32)

        hit_prob_v, exp_time_v = self.harvester.simulate_first_passage_times_gpu(
            prices=prices_pos, drifts=drifts, vols=vols_zero_neg, targets=targets_pos, num_paths=10000
        )
        self.assertFalse(torch.isnan(hit_prob_v).any().item())
        self.assertFalse(torch.isnan(exp_time_v).any().item())

    def test_harvester_evaluate_holdings_extreme_price_scale(self):
        """evaluate_holdings handles wide price ranges ($0.05 penny stock to $50,000 mega stock)."""
        holdings = [
            {"symbol": "MEGA", "shares": 5.0, "entry_price": 50000.0, "current_price": 52000.0},
            {"symbol": "PENNY", "shares": 2000.0, "entry_price": 0.05, "current_price": 0.06},
            {"symbol": "STABLE", "shares": 100.0, "entry_price": 100.0, "current_price": 95.0},
        ]
        res = self.harvester.evaluate_holdings(holdings=holdings)
        self.assertIn("holdings", res)
        self.assertEqual(len(res["holdings"]), 3)
        for h in res["holdings"]:
            self.assertFalse(math.isnan(h["dynamic_tp"]))
            self.assertFalse(math.isnan(h["dynamic_sl"]))
            self.assertGreater(h["dynamic_tp"], 0.0)
            self.assertGreater(h["dynamic_sl"], 0.0)


class TestAdversarialOptionsOrderGating(unittest.TestCase):
    """Probes exact 09:30:00 AM EDT and 16:00:00 PM EDT boundary transitions."""

    def setUp(self):
        self.bridge = Level2OptionsCampaignBridge()

    def test_opening_bell_exact_transitions(self):
        """
        Boundary probe at 9:30:00 AM EDT:
        - 09:29:59 EDT -> extended_hours (closed for options)
        - 09:30:00 EDT -> regular_hours (OPEN for options)
        - 09:30:01 EDT -> regular_hours (OPEN for options)
        """
        # Mon Oct 19, 2026: 09:29:59 EDT is 13:29:59 UTC
        dt_pre = datetime(2026, 10, 19, 13, 29, 59, tzinfo=timezone.utc)
        is_open_pre, et_dec_pre, sess_pre = self.bridge.get_market_hours_session(dt_pre)
        self.assertFalse(is_open_pre, "09:29:59 EDT must be closed for options")
        self.assertEqual(sess_pre, "extended_hours")
        self.assertLess(et_dec_pre, 9.50)
        self.assertFalse(self.bridge.is_regular_market_hours(dt_pre))

        # Mon Oct 19, 2026: 09:30:00 EDT is 13:30:00 UTC (exact opening tick)
        dt_open = datetime(2026, 10, 19, 13, 30, 0, tzinfo=timezone.utc)
        is_open_curr, et_dec_curr, sess_curr = self.bridge.get_market_hours_session(dt_open)
        self.assertTrue(is_open_curr, "09:30:00 EDT must be OPEN for options")
        self.assertEqual(sess_curr, "regular_hours")
        self.assertAlmostEqual(et_dec_curr, 9.50, places=5)
        self.assertTrue(self.bridge.is_regular_market_hours(dt_open))

        # Mon Oct 19, 2026: 09:30:01 EDT is 13:30:01 UTC (1 second into regular hours)
        dt_post = datetime(2026, 10, 19, 13, 30, 1, tzinfo=timezone.utc)
        is_open_post, et_dec_post, sess_post = self.bridge.get_market_hours_session(dt_post)
        self.assertTrue(is_open_post, "09:30:01 EDT must be OPEN for options")
        self.assertEqual(sess_post, "regular_hours")
        self.assertGreater(et_dec_post, 9.50)
        self.assertTrue(self.bridge.is_regular_market_hours(dt_post))

    def test_closing_bell_exact_transitions(self):
        """
        Boundary probe at 16:00:00 PM EDT:
        - 15:59:59 EDT -> regular_hours (OPEN for options)
        - 16:00:00 EDT -> extended_hours (closed for options)
        - 16:00:01 EDT -> extended_hours (closed for options)
        """
        # Mon Oct 19, 2026: 15:59:59 EDT is 19:59:59 UTC (last second of regular trading)
        dt_pre = datetime(2026, 10, 19, 19, 59, 59, tzinfo=timezone.utc)
        is_open_pre, et_dec_pre, sess_pre = self.bridge.get_market_hours_session(dt_pre)
        self.assertTrue(is_open_pre, "15:59:59 EDT must be OPEN for options")
        self.assertEqual(sess_pre, "regular_hours")
        self.assertLess(et_dec_pre, 16.00)
        self.assertTrue(self.bridge.is_regular_market_hours(dt_pre))

        # Mon Oct 19, 2026: 16:00:00 EDT is 20:00:00 UTC (exact closing bell)
        dt_close = datetime(2026, 10, 19, 20, 0, 0, tzinfo=timezone.utc)
        is_open_curr, et_dec_curr, sess_curr = self.bridge.get_market_hours_session(dt_close)
        self.assertFalse(is_open_curr, "16:00:00 EDT must be CLOSED for options")
        self.assertEqual(sess_curr, "extended_hours")
        self.assertAlmostEqual(et_dec_curr, 16.00, places=5)
        self.assertFalse(self.bridge.is_regular_market_hours(dt_close))

        # Mon Oct 19, 2026: 16:00:01 EDT is 20:00:01 UTC (1 second into postmarket)
        dt_post = datetime(2026, 10, 19, 20, 0, 1, tzinfo=timezone.utc)
        is_open_post, et_dec_post, sess_post = self.bridge.get_market_hours_session(dt_post)
        self.assertFalse(is_open_post, "16:00:01 EDT must be CLOSED for options")
        self.assertEqual(sess_post, "extended_hours")
        self.assertGreater(et_dec_post, 16.00)
        self.assertFalse(self.bridge.is_regular_market_hours(dt_post))

    def test_weekend_recess_gating(self):
        """Weekend sessions (Saturday all day, Sunday before 8:00 PM EDT) must be closed for options."""
        # Saturday Oct 17, 2026 14:00 EDT
        dt_sat = datetime(2026, 10, 17, 18, 0, 0, tzinfo=timezone.utc)
        is_open_sat, _, sess_sat = self.bridge.get_market_hours_session(dt_sat)
        self.assertFalse(is_open_sat)
        self.assertEqual(sess_sat, "weekend_recess")
        self.assertTrue(self.bridge.is_market_in_weekend_recess(dt_sat))

        # Sunday Oct 18, 2026 19:59 EDT (1 minute before ATS reopen)
        dt_sun_pre = datetime(2026, 10, 18, 23, 59, 0, tzinfo=timezone.utc)
        is_open_sun_pre, _, sess_sun_pre = self.bridge.get_market_hours_session(dt_sun_pre)
        self.assertFalse(is_open_sun_pre)
        self.assertEqual(sess_sun_pre, "weekend_recess")
        self.assertTrue(self.bridge.is_market_in_weekend_recess(dt_sun_pre))


class TestAdversarialExpirationDefenseBoundary(unittest.TestCase):
    """Probes exact 3:00 PM EDT (15:00 ET) options expiration defense boundary."""

    def setUp(self):
        self.bridge = Level2OptionsCampaignBridge()
        self.zero_dte_positions = [
            {"contract_id": "opt-exp-0", "symbol": "APLD", "quantity": 2, "current_mark": 1.20, "dte": 0}
        ]
        self.positive_dte_positions = [
            {"contract_id": "opt-exp-pos", "symbol": "CRWD", "quantity": 1, "current_mark": 5.00, "dte": 7}
        ]

    def test_expiration_defense_exact_145959_idle(self):
        """At 14:59:59 EDT (decimal 14.9997), expiration defense must remain idle (0 actions)."""
        dt_145959 = datetime(2026, 10, 16, 18, 59, 59, tzinfo=timezone.utc) # 14:59:59 EDT
        actions = self.bridge.run_expiration_defense(current_dt=dt_145959, open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions), 0, "Expiration defense must not trigger before 15:00:00 ET")

        # String representation boundary
        actions_str = self.bridge.run_expiration_defense(current_dt="14:59:59", open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions_str), 0)

        # Decimal hour boundary
        actions_dec = self.bridge.run_expiration_defense(current_dt=14.9999, open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions_dec), 0)

    def test_expiration_defense_exact_150000_triggers(self):
        """At exact 15:00:00 EDT (decimal 15.0000), expiration defense MUST trigger closeout."""
        dt_150000 = datetime(2026, 10, 16, 19, 0, 0, tzinfo=timezone.utc) # 15:00:00 EDT
        actions = self.bridge.run_expiration_defense(current_dt=dt_150000, open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions), 1, "Expiration defense must trigger at 15:00:00 ET")
        act = actions[0]
        self.assertEqual(act["action"], "closeout")
        self.assertEqual(act["symbol"], "APLD")
        self.assertEqual(act["quantity"], 2)
        # Price must be 95% of mark: 1.20 * 0.95 = 1.14
        self.assertEqual(act["price"], 1.14)

        # String representation
        actions_str = self.bridge.run_expiration_defense(current_dt="15:00:00", open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions_str), 1)

        # Decimal 15.00
        actions_dec = self.bridge.run_expiration_defense(current_dt=15.00, open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions_dec), 1)

    def test_expiration_defense_after_1500_triggers(self):
        """At 15:00:01 EDT and 15:15:00 EDT, expiration defense continues to trigger closeout."""
        dt_150001 = datetime(2026, 10, 16, 19, 0, 1, tzinfo=timezone.utc) # 15:00:01 EDT
        actions_1s = self.bridge.run_expiration_defense(current_dt=dt_150001, open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions_1s), 1)

        dt_151500 = datetime(2026, 10, 16, 19, 15, 0, tzinfo=timezone.utc) # 15:15:00 EDT
        actions_15m = self.bridge.run_expiration_defense(current_dt=dt_151500, open_positions=self.zero_dte_positions)
        self.assertEqual(len(actions_15m), 1)

    def test_expiration_defense_leaves_positive_dte_untouched(self):
        """Positions with DTE > 0 must remain completely untouched by 0 DTE expiration defense."""
        dt_150500 = datetime(2026, 10, 16, 19, 5, 0, tzinfo=timezone.utc)
        actions = self.bridge.run_expiration_defense(current_dt=dt_150500, open_positions=self.positive_dte_positions)
        self.assertEqual(len(actions), 0, "Non-zero DTE positions must not be closed by expiration defense")

    def test_expiration_defense_minimum_floor_price_math(self):
        """Aggressive closeout price formula max(0.01, round(mark * 0.95, 2)) must never drop below $0.01."""
        penny_pos = [{"contract_id": "opt-penny", "symbol": "DJT", "quantity": 1, "current_mark": 0.01, "dte": 0}]
        actions = self.bridge.run_expiration_defense(current_dt="15:00", open_positions=penny_pos)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["price"], 0.01)


class TestAdversarialSpreadGuardBoundary(unittest.TestCase):
    """Probes exact $0.05 vs $0.05001 off-hours spread guard threshold."""

    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.now_iso = self.now.isoformat()

    def _make_quote(self, bid: float, ask: float) -> dict:
        return {
            "symbol": "AAPL",
            "bid": bid,
            "ask": ask,
            "observed_at": self.now_iso,
            "received_at": self.now_iso,
            "source": "robinhood",
            "synthetic": False,
        }

    def test_spread_guard_exact_005_allowed(self):
        """Off-hours bid-ask spread of exactly $0.05 must be ALLOWED (empty error string)."""
        # Bid = $10.00, Ask = $10.05 -> Ask - Bid = $0.05
        q = self._make_quote(bid=10.00, ask=10.05)
        err = validate_quote(q, max_age=60, now=self.now, allow_offhours=True)
        self.assertEqual(err, "", f"Spread of exactly $0.05 must be permitted, got error: {err}")

        # Decimal precision check
        self.assertFalse(money("10.05") - money("10.00") > Decimal("0.05"))

    def test_spread_guard_005001_rejected(self):
        """Off-hours bid-ask spread of $0.05001 must be strictly REJECTED."""
        # Bid = $10.00, Ask = $10.05001 -> Ask - Bid = $0.05001 > $0.05
        q = self._make_quote(bid=10.00, ask=10.05001)
        err = validate_quote(q, max_age=60, now=self.now, allow_offhours=True)
        self.assertEqual(err, "Spread guard exceeded: off-hours spread exceeds $0.05")

        # Decimal precision check
        self.assertTrue(money("10.05001") - money("10.00") > Decimal("0.05"))

    def test_spread_guard_0051_rejected(self):
        """Off-hours bid-ask spread of $0.051 must be strictly REJECTED."""
        q = self._make_quote(bid=10.00, ask=10.051)
        err = validate_quote(q, max_age=60, now=self.now, allow_offhours=True)
        self.assertEqual(err, "Spread guard exceeded: off-hours spread exceeds $0.05")

    def test_spread_guard_crossed_and_zero_bid_rejected(self):
        """Crossed quotes (ask < bid) and non-positive bids (bid <= 0) must be rejected."""
        # Crossed quote: bid $10.00, ask $9.95
        q_crossed = self._make_quote(bid=10.00, ask=9.95)
        err_crossed = validate_quote(q_crossed, max_age=60, now=self.now, allow_offhours=True)
        self.assertEqual(err_crossed, "Invalid or crossed bid/ask")

        # Zero bid: bid $0.00, ask $1.00
        q_zero_bid = self._make_quote(bid=0.00, ask=1.00)
        err_zero = validate_quote(q_zero_bid, max_age=60, now=self.now, allow_offhours=True)
        self.assertEqual(err_zero, "Invalid or crossed bid/ask")

        # Negative bid: bid -$1.00, ask $1.00
        q_neg_bid = self._make_quote(bid=-1.00, ask=1.00)
        err_neg = validate_quote(q_neg_bid, max_age=60, now=self.now, allow_offhours=True)
        self.assertEqual(err_neg, "Invalid or crossed bid/ask")

    def test_regular_hours_spread_guard_exemption(self):
        """During regular market hours (allow_offhours=False), off-hours spread guard does not reject wide spreads."""
        # Spread $0.20 during regular hours
        q_wide = self._make_quote(bid=100.00, ask=100.20)
        err = validate_quote(q_wide, max_age=60, now=self.now, allow_offhours=False)
        self.assertEqual(err, "", "Wide spreads are permissible during regular market hours")


if __name__ == "__main__":
    unittest.main()
