#!/usr/bin/env python3
"""
test_adversarial_tier5_core.py - Phase 2 Tier 5 Adversarial Coverage Hardening Suite.
Author: challenger_m6_1 (teamwork_preview_challenger)

Empirically stress-tests the three core campaign engines on NVIDIA GeForce RTX 4080 (CUDA SM 8.9):
1. GPUOptionsPricer:
   - Extreme volatility (sigma = 0.001 vs 5.0)
   - Extreme moneyness (S/K = 0.1 vs 10.0)
   - 0 DTE and micro-expiration autograd stability (T <= 1e-7, T = 1e-5)
   - Heston Feller condition severe violations (2*kappa*theta << xi^2, up to 1:50 violation ratio)
   - Merton extreme jump arrival intensity (lambda = 50.0, mu_j = -0.5, sigma_j = 0.4)
   - VRAM memory stability and tensor release across repeated 5,000,000-path simulations
2. RobinhoodOptionsBridge:
   - Offline simulation feed boundary and fallback cases (unregistered symbols, extreme strikes, empty feeds)
   - Malformed order payloads (missing fields, invalid types, negative prices/quantities, bad legs)
   - Crossed bid-ask quotes and order book depths (bid > ask, zero-spread invariance)
   - High-concurrency thread access (32+ concurrent worker threads across chains, instruments, quotes, orders)
   - Cache partitioning and TTL isolation (live_* vs sim_* keys, corruption resistance)
3. OptionsRiskGuard:
   - Boundary cash locks (insufficient cash by $0.01 vs exact match)
   - Exact $1,000.00 hard account ceiling threshold ($1,000.00 allowed, $1,000.01 rejected)
   - -$150.00 daily loss circuit breaker trip timing (realized + unrealized, closing order bypass, session reset)
   - 32-thread concurrent lock/release contention without race conditions or budget over-allocation
   - Quarter-Kelly dynamic sizing clamping (zero edge, budget < $100, [$100, $250] clamping, mathematical invariants)
"""

import math
import os
import sys
import time
import uuid
import random
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

import torch

# Ensure campaign root is in sys.path
CAMPAIGN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from gpu_options_pricer import (
    GPUOptionsPricer,
    PricingEngineConfig,
    PricingResult,
)
from rh_options_bridge import (
    RobinhoodOptionsBridge,
    OptionChain,
    OptionContract,
    OptionQuote,
    OrderBookSnapshot,
    OrderLeg,
    OptionOrderPayload,
    OptionDataCache,
    SyntheticMarketFeed,
    BridgeOrderValidationError,
    AnalyticalGreeksCalculator,
    NAMESPACE_OPTIONS,
)
from risk_guard import (
    OptionsRiskGuard,
    RiskGuard,
    RiskAssertionError,
    NakedCallViolationError,
    CollateralViolationError,
    BudgetExceededError,
    RiskBudgetState,
    CollateralLockRecord,
    AllocationDecision,
)


class TestTier5AdversarialGPUPricer(unittest.TestCase):
    """Tier 5 Adversarial Stress Suite for GPUOptionsPricer on NVIDIA RTX 4080."""

    @classmethod
    def setUpClass(cls):
        cls.pricer = GPUOptionsPricer(device="cuda")
        print(f"\n[TIER 5 ADVERSARIAL PRICER] Hardware: {cls.pricer.device} ({cls.pricer.device_name})")
        if not cls.pricer.is_cuda:
            raise RuntimeError("CRITICAL: GPUOptionsPricer must execute on CUDA hardware for Tier 5!")

    def setUp(self):
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 1. Extreme Volatility (0.001 vs 5.0)
    # -----------------------------------------------------------------------
    def test_extreme_volatility_analytical_and_5m_mc(self):
        """Stress-test analytical Black-Scholes and 5M Monte Carlo at sigma=0.001 and sigma=5.0."""
        S0 = 100.0
        K = 100.0
        T = 0.5
        r = 0.05

        # 1A. Low Volatility Limit: sigma = 0.001
        low_sigma = 0.001
        bs_low_call = self.pricer.price_black_scholes_analytical(S0, K, T, r, low_sigma, "call")
        bs_low_put = self.pricer.price_black_scholes_analytical(S0, K, T, r, low_sigma, "put")

        # Under low vol with S=K, Call -> S - K*exp(-rT), Put -> 0
        expected_call_low = S0 - K * math.exp(-r * T)
        self.assertAlmostEqual(bs_low_call.price, expected_call_low, places=2)
        self.assertAlmostEqual(bs_low_put.price, 0.0, places=2)
        self.assertFalse(math.isnan(bs_low_call.delta))
        self.assertFalse(math.isinf(bs_low_call.delta))
        self.assertGreaterEqual(bs_low_call.delta, 0.99)
        self.assertAlmostEqual(bs_low_put.delta, 0.0, places=2)

        # 5M Monte Carlo on CUDA with low sigma
        mc_low_call = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=low_sigma,
            option_type="call", paths=5_000_000, model="gbm", seed=42
        )
        self.assertFalse(math.isnan(mc_low_call.price))
        self.assertFalse(math.isinf(mc_low_call.price))
        self.assertAlmostEqual(mc_low_call.price, expected_call_low, delta=0.05)

        # 1B. Hyper-Volatility Limit: sigma = 5.0 (500% annualized)
        high_sigma = 5.0
        bs_high_call = self.pricer.price_black_scholes_analytical(S0, K, T, r, high_sigma, "call")
        bs_high_put = self.pricer.price_black_scholes_analytical(S0, K, T, r, high_sigma, "put")

        self.assertFalse(math.isnan(bs_high_call.price))
        self.assertFalse(math.isinf(bs_high_call.price))
        self.assertLessEqual(bs_high_call.price, S0)
        self.assertLessEqual(bs_high_put.price, K * math.exp(-r * T))

        # Put-Call Parity: C - P == S - K*exp(-rT)
        parity_diff = (bs_high_call.price - bs_high_put.price) - (S0 - K * math.exp(-r * T))
        self.assertAlmostEqual(parity_diff, 0.0, places=4)

        # 5M Monte Carlo on CUDA with hyper sigma
        mc_high_call = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=high_sigma,
            option_type="call", paths=5_000_000, model="gbm", seed=42
        )
        self.assertFalse(math.isnan(mc_high_call.price))
        self.assertFalse(math.isinf(mc_high_call.price))
        self.assertLessEqual(mc_high_call.price, S0)
        # Under hyper-volatility (sigma=5.0), standard error of lognormal paths is ~23.75.
        # Verify simulated price is within statistical confidence bound (< 3.0 * standard_error) and delta=10.0
        se = mc_high_call.mc_standard_error or 25.0
        self.assertAlmostEqual(mc_high_call.price, bs_high_call.price, delta=max(10.0, 3.0 * se))

    # -----------------------------------------------------------------------
    # 2. Extreme Moneyness (S/K = 0.1 vs 10.0)
    # -----------------------------------------------------------------------
    def test_extreme_moneyness_autograd_and_lsm(self):
        """Stress-test deep OTM (S/K = 0.1) and deep ITM (S/K = 10.0) across autograd and American LSM."""
        T = 0.25
        r = 0.04
        sigma = 0.30

        # 2A. Deep OTM Call / Deep ITM Put: S = 10.0, K = 100.0 (S/K = 0.1)
        greeks_otm = self.pricer.autograd_greeks(
            S0=10.0, K=100.0, T=T, r=r, sigma=sigma, option_type="call", paths=500_000, seed=123
        )
        self.assertFalse(math.isnan(greeks_otm["price"]))
        self.assertFalse(math.isnan(greeks_otm["delta"]))
        self.assertAlmostEqual(greeks_otm["price"], 0.0, places=4)
        self.assertAlmostEqual(greeks_otm["delta"], 0.0, places=4)

        # American Put at S = 10.0, K = 100.0 (Deep ITM)
        # American Put must satisfy intrinsic lower bound: K - S = 90.0
        lsm_deep_itm = self.pricer.price_american_lsm(
            spot=10.0, strike=100.0, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="put", steps=20, paths=50_000, seed=123
        )
        self.assertFalse(math.isnan(lsm_deep_itm.price))
        self.assertGreaterEqual(lsm_deep_itm.price, 90.0 - 1e-4)

        # 2B. Deep ITM Call / Deep OTM Put: S = 100.0, K = 10.0 (S/K = 10.0)
        greeks_itm = self.pricer.autograd_greeks(
            S0=100.0, K=10.0, T=T, r=r, sigma=sigma, option_type="call", paths=500_000, seed=123
        )
        expected_call_val = 100.0 - 10.0 * math.exp(-r * T)
        self.assertAlmostEqual(greeks_itm["price"], expected_call_val, delta=0.1)
        self.assertAlmostEqual(greeks_itm["delta"], 1.0, places=2)

        # American Put at S = 100.0, K = 10.0 (Deep OTM: 0 ITM paths)
        lsm_deep_otm = self.pricer.price_american_lsm(
            spot=100.0, strike=10.0, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="put", steps=20, paths=50_000, seed=123
        )
        self.assertFalse(math.isnan(lsm_deep_otm.price))
        self.assertAlmostEqual(lsm_deep_otm.price, 0.0, places=3)
        self.assertGreaterEqual(lsm_deep_otm.price, 0.0)

    # -----------------------------------------------------------------------
    # 3. 0 DTE Autograd & Micro-Expiry Stability
    # -----------------------------------------------------------------------
    def test_zero_dte_and_micro_expiry_autograd(self):
        """Stress-test T <= 1e-7 and micro-expiration (T = 1e-5 ~ 5 minutes) autograd stability."""
        S0 = 105.0
        K = 100.0
        r = 0.05
        sigma = 0.25

        # 3A. Exact 0 DTE (T = 0.0)
        greeks_zero = self.pricer.autograd_greeks(
            S0=S0, K=K, T=0.0, r=r, sigma=sigma, option_type="call"
        )
        self.assertEqual(greeks_zero["price"], 5.0)
        self.assertEqual(greeks_zero["delta"], 1.0)
        self.assertEqual(greeks_zero["gamma"], 0.0)
        self.assertEqual(greeks_zero["theta"], 0.0)
        self.assertEqual(greeks_zero["vega"], 0.0)
        self.assertEqual(greeks_zero["rho"], 0.0)

        # 3B. Micro-Expiration (T = 1e-5 ~ 5 minutes)
        t_micro = 1e-5
        greeks_micro = self.pricer.autograd_greeks(
            S0=S0, K=K, T=t_micro, r=r, sigma=sigma, option_type="call", paths=500_000, seed=42
        )
        self.assertFalse(math.isnan(greeks_micro["price"]))
        self.assertFalse(math.isnan(greeks_micro["delta"]))
        self.assertFalse(math.isnan(greeks_micro["gamma"]))
        self.assertFalse(math.isnan(greeks_micro["theta"]))
        self.assertFalse(math.isnan(greeks_micro["vega"]))
        self.assertFalse(math.isnan(greeks_micro["rho"]))
        self.assertAlmostEqual(greeks_micro["price"], 5.0, delta=0.05)
        self.assertAlmostEqual(greeks_micro["delta"], 1.0, places=1)

    # -----------------------------------------------------------------------
    # 4. Heston Feller Condition Violations
    # -----------------------------------------------------------------------
    def test_heston_feller_condition_severe_violations(self):
        """Stress-test Heston stochastic volatility with severe Feller violations (2*kappa*theta << xi^2)."""
        S0 = 100.0
        K = 100.0
        T = 0.5
        v0 = 0.04
        kappa = 1.0
        theta = 0.04
        # 2 * kappa * theta = 0.08
        # Test extreme vol-of-vol: xi = 2.0 -> xi^2 = 4.0 (Violation Ratio = 50x)
        xi_extreme = 2.0
        rho = -0.70

        # Simulate 1,000,000 paths
        price_paths, var_paths = self.pricer.heston_stochastic_vol_paths(
            S0=S0, v0=v0, kappa=kappa, theta=theta, xi=xi_extreme, rho=rho,
            T=T, steps=20, paths=1_000_000
        )

        # Full truncation Euler-Maruyama must ensure variance is strictly non-negative
        self.assertTrue((var_paths >= 0.0).all().item(), "Heston variance must never be negative!")
        self.assertFalse(torch.isnan(var_paths).any().item(), "Heston variance paths must not contain NaN!")
        self.assertFalse(torch.isnan(price_paths).any().item(), "Heston price paths must not contain NaN!")
        self.assertTrue((price_paths > 0.0).all().item(), "Heston prices must remain strictly positive!")

        # Price option via high-level price_monte_carlo
        res_heston = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=0.05, iv=0.20,
            option_type="call", paths=1_000_000, model="heston", steps=20,
            v0=v0, kappa=kappa, theta=theta, xi=xi_extreme, rho=rho, seed=777
        )
        self.assertFalse(math.isnan(res_heston.price))
        self.assertGreater(res_heston.price, 0.0)
        self.assertLessEqual(res_heston.price, S0)

    # -----------------------------------------------------------------------
    # 5. Merton Extreme Jump Intensity & Negative Shocks
    # -----------------------------------------------------------------------
    def test_merton_extreme_jump_intensity(self):
        """Stress-test Merton Jump-Diffusion with high jump arrival (lambda=50.0) and severe shocks."""
        S0 = 50.0
        K = 50.0
        T = 0.5
        r = 0.04
        sigma = 0.25

        # 50 jumps/year with -50% mean log shock and 40% jump vol
        lambda_jump = 50.0
        mu_j = -0.50
        sigma_j = 0.40

        paths_merton = self.pricer.merton_jump_diffusion_paths(
            S0=S0, mu=r, sigma=sigma, lambda_jump=lambda_jump,
            mu_j=mu_j, sigma_j=sigma_j, T=T, steps=20, paths=1_000_000, antithetic=True
        )

        self.assertFalse(torch.isnan(paths_merton).any().item())
        self.assertFalse(torch.isinf(paths_merton).any().item())
        self.assertTrue((paths_merton > 0.0).all().item())

        res_merton = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="put", paths=1_000_000, model="merton", steps=20,
            lambda_jump=lambda_jump, mu_j=mu_j, sigma_j=sigma_j, seed=888
        )
        self.assertFalse(math.isnan(res_merton.price))
        self.assertGreater(res_merton.price, 0.0)
        self.assertLessEqual(res_merton.price, K * math.exp(-r * T))

    # -----------------------------------------------------------------------
    # 6. Tensor Memory Release Under Repeated 5M Simulations
    # -----------------------------------------------------------------------
    def test_tensor_memory_release_repeated_5m_simulations(self):
        """Stress-test VRAM memory release across 10 successive 5,000,000-path Monte Carlo runs on RTX 4080."""
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        initial_allocated_bytes = torch.cuda.memory_allocated()

        print(f"\n  [VRAM AUDIT] Baseline allocated: {initial_allocated_bytes / (1024**2):.2f} MB")

        # Execute 10 successive 5M-path simulations
        for i in range(10):
            res = self.pricer.price_monte_carlo(
                spot=100.0, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.20,
                option_type="call", paths=5_000_000, model="gbm", seed=100 + i
            )
            self.assertGreater(res.price, 0.0)
            self.assertEqual(res.paths, 5_000_000)

        torch.cuda.synchronize()
        final_allocated_bytes = torch.cuda.memory_allocated()
        allocated_diff_mb = (final_allocated_bytes - initial_allocated_bytes) / (1024 ** 2)
        print(f"  [VRAM AUDIT] Post-10x 5M runs allocated: {final_allocated_bytes / (1024**2):.2f} MB (Delta: {allocated_diff_mb:.2f} MB)")

        # Verify no memory leak: allocated VRAM delta must be under 32 MB after 10 runs
        self.assertLess(allocated_diff_mb, 32.0, "VRAM memory leak detected across repeated 5M simulations!")


class TestTier5AdversarialBridge(unittest.TestCase):
    """Tier 5 Adversarial Stress Suite for RobinhoodOptionsBridge."""

    def setUp(self):
        self.bridge = RobinhoodOptionsBridge(mode="sim")

    def tearDown(self):
        self.bridge.close()

    # -----------------------------------------------------------------------
    # 1. Offline Simulation Feed Boundary & Fallback Cases
    # -----------------------------------------------------------------------
    def test_bridge_offline_feed_boundary_cases(self):
        """Stress-test offline simulation feed with exotic/unregistered symbols, extreme strikes, empty inputs."""
        # Unregistered exotic symbol generates clean fallback
        chain = self.bridge.get_chains("EXOTIC_SYM_999")
        self.assertIsInstance(chain, OptionChain)
        self.assertEqual(chain.symbol, "EXOTIC_SYM_999")
        self.assertGreater(len(chain.expiration_dates), 0)

        # Empty quotes query
        empty_quotes = self.bridge.get_quotes([])
        self.assertEqual(empty_quotes, [])

        # Nonexistent synthetic contract ID returns default valid quote
        bogus_cid = "bogus-uuid-0000-0000-0000"
        quote = self.bridge.feed.get_quote_for_contract(bogus_cid)
        self.assertIsInstance(quote, OptionQuote)
        self.assertEqual(quote.contract_id, bogus_cid)
        self.assertGreater(quote.bid, 0.0)
        self.assertGreater(quote.ask, quote.bid)
        self.assertTrue(quote.has_valid_greeks())

        # Strike corridor with zero matches returns empty list, not crash
        out_of_bounds = self.bridge.get_instruments("SOFI", min_strike=500.0, max_strike=600.0)
        self.assertEqual(out_of_bounds, [])

    # -----------------------------------------------------------------------
    # 2. Malformed Payloads & Order Validation
    # -----------------------------------------------------------------------
    def test_bridge_malformed_order_payloads(self):
        """Stress-test order review and placement against malformed payloads."""
        # 2A. Missing account_number
        with self.assertRaises(BridgeOrderValidationError):
            OptionOrderPayload(account_number="", legs=[OrderLeg("id1", "buy", "open", 1)], quantity=1, price=1.0).validate()

        # 2B. Empty legs
        with self.assertRaises(BridgeOrderValidationError):
            OptionOrderPayload(account_number="123", legs=[], quantity=1, price=1.0).validate()

        # 2C. Legs > 4
        with self.assertRaises(BridgeOrderValidationError):
            five_legs = [OrderLeg(f"id{i}", "buy", "open", 1) for i in range(5)]
            OptionOrderPayload(account_number="123", legs=five_legs, quantity=1, price=1.0).validate()

        # 2D. Invalid side or position_effect
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg(option_id="id1", side="hold", position_effect="open", ratio_quantity=1).validate()

        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg(option_id="id1", side="buy", position_effect="destroy", ratio_quantity=1).validate()

        # 2E. Non-integer or non-positive quantity / price
        with self.assertRaises(BridgeOrderValidationError):
            OptionOrderPayload(account_number="123", legs=[OrderLeg("id1", "buy", "open", 1)], quantity=0, price=1.0).validate()

        with self.assertRaises(BridgeOrderValidationError):
            OptionOrderPayload(account_number="123", legs=[OrderLeg("id1", "buy", "open", 1)], quantity=1, price=-2.50).validate()

        with self.assertRaises(BridgeOrderValidationError):
            OptionOrderPayload(account_number="123", legs=[OrderLeg("id1", "buy", "open", 1)], quantity=1, price=float("nan")).validate()

        # 2F. Multi-leg missing direction
        with self.assertRaises(BridgeOrderValidationError):
            two_legs = [OrderLeg("id1", "sell", "open", 1), OrderLeg("id2", "buy", "open", 1)]
            OptionOrderPayload(account_number="123", legs=two_legs, quantity=1, price=1.0, direction=None).validate()

    # -----------------------------------------------------------------------
    # 3. Crossed Bid-Ask Quotes & Book Invariance
    # -----------------------------------------------------------------------
    def test_bridge_crossed_bid_ask_quotes(self):
        """Stress-test OptionQuote and OrderBookSnapshot when bid > ask (crossed market)."""
        # Crossed OptionQuote
        crossed_quote = OptionQuote(
            contract_id="test-crossed-1",
            bid=5.00,
            bid_size=10,
            ask=4.00,
            ask_size=10,
            mark=4.50,
            volume=100,
            open_interest=500,
            implied_volatility=0.40,
            delta=0.50,
            gamma=0.05,
            theta=-0.02,
            vega=0.10,
            rho=0.01,
        )
        # Invariant: spread must be clamped to non-negative (max(0.0, ask - bid) = 0.0)
        self.assertEqual(crossed_quote.spread, 0.0)
        self.assertEqual(crossed_quote.spread_bps, 0.0)

        # Crossed OrderBookSnapshot
        crossed_book = OrderBookSnapshot(
            symbol="SOFI",
            timestamp="2026-10-07T12:00:00Z",
            bids=((10.50, 100.0),),
            asks=((10.00, 100.0),),
        )
        self.assertEqual(crossed_book.spread, 0.0)
        self.assertEqual(crossed_book.mid_price, 10.25)

    # -----------------------------------------------------------------------
    # 4. Concurrent Thread Access (32+ Threads)
    # -----------------------------------------------------------------------
    def test_bridge_concurrent_access_32_threads(self):
        """Stress-test 32 simultaneous worker threads querying chains, instruments, quotes, and books."""
        symbols = ["SOFI", "F", "PLTR", "CLOV", "MARA"]
        errors = []

        def worker_task(thread_id: int):
            try:
                sym = symbols[thread_id % len(symbols)]
                chain = self.bridge.get_chains(sym)
                if not chain.chain_id:
                    errors.append(f"Thread {thread_id}: empty chain_id for {sym}")

                instruments = self.bridge.get_instruments(sym)
                if len(instruments) == 0:
                    errors.append(f"Thread {thread_id}: 0 instruments for {sym}")

                cids = [c.contract_id for c in instruments[:5]]
                quotes = self.bridge.get_quotes(cids)
                if len(quotes) != len(cids):
                    errors.append(f"Thread {thread_id}: quotes count mismatch")

                book = self.bridge.get_order_book(sym)
                if book.best_bid <= 0.0:
                    errors.append(f"Thread {thread_id}: invalid book best_bid")
            except Exception as e:
                errors.append(f"Thread {thread_id} crashed: {e}")

        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(worker_task, i) for i in range(32)]
            for f in as_completed(futures):
                f.result()

        self.assertEqual(errors, [], f"Concurrency errors observed in bridge: {errors}")

    # -----------------------------------------------------------------------
    # 5. Cache Isolation and Partitioning
    # -----------------------------------------------------------------------
    def test_bridge_cache_isolation_and_partitioning(self):
        """Verify partition isolation between live and sim cache tags and corrupted file resistance."""
        cache = self.bridge.cache

        # Set sim data
        cache.set("chains", "test_sofi", {"symbol": "SOFI", "mode": "sim"}, source="sim")
        # Querying with source="live" must return None (cross-mode isolation)
        self.assertIsNone(cache.get("chains", "test_sofi", source="live"))
        # Querying with source="sim" returns data
        res_sim = cache.get("chains", "test_sofi", source="sim")
        self.assertEqual(res_sim["mode"], "sim")

        # Corrupted cache file resistance
        corrupt_path = os.path.join(cache.cache_dir, "chains", "corrupt_key.json")
        with open(corrupt_path, "w", encoding="utf-8") as f:
            f.write("{ INVALID JSON NOT COMPLETE ...")
        # Must return None gracefully, no unhandled exception
        self.assertIsNone(cache.get("chains", "corrupt_key"))
        if os.path.exists(corrupt_path):
            os.remove(corrupt_path)


class TestTier5AdversarialRiskGuard(unittest.TestCase):
    """Tier 5 Adversarial Stress Suite for OptionsRiskGuard."""

    def setUp(self):
        self.guard = OptionsRiskGuard(max_capital=1000.0, circuit_breaker_limit=-150.0)

    # -----------------------------------------------------------------------
    # 1. Boundary Cash Locks ($1,000 Exact vs Over)
    # -----------------------------------------------------------------------
    def test_risk_guard_boundary_cash_locks(self):
        """Stress-test boundary cash allocation: exact matching vs $0.01 shortfall."""
        # Initial cash: $1,000.00
        # Can allocate exactly $1,000.00 for strike $10.00 CSP (1 contract = $1,000.00)
        can_alloc, reason = self.guard.can_allocate_csp(strike=10.00, contracts=1)
        self.assertTrue(can_alloc)

        # Cannot allocate strike $10.01 CSP (1 contract = $1,001.00 > $1,000.00)
        can_alloc_over, reason_over = self.guard.can_allocate_csp(strike=10.01, contracts=1)
        self.assertFalse(can_alloc_over)
        self.assertIn("Insufficient cash collateral", reason_over)

        # Lock exactly $1,000.00
        order_exact = {
            "ref_id": "ord-exact-1000",
            "quantity": 1,
            "strike": 10.00,
            "strategy_type": "csp",
            "legs": [{"side": "sell", "option_type": "put", "strike_price": 10.00, "position_effect": "open"}],
        }
        self.assertTrue(self.guard.lock_collateral_for_order(order_exact))
        self.assertEqual(self.guard.locked_cash, 1000.00)
        self.assertEqual(self.guard.get_available_cash(), 0.00)

        # Subsequent allocation requiring even $1.00 is rejected
        can_alloc_sub, _ = self.guard.can_allocate_csp(strike=1.00, contracts=1)
        self.assertFalse(can_alloc_sub)

        # Release lock restores available cash
        self.guard.release_collateral_for_fill({"order_ref_id": "ord-exact-1000"})
        self.assertEqual(self.guard.locked_cash, 0.00)
        self.assertEqual(self.guard.get_available_cash(), 1000.00)

    # -----------------------------------------------------------------------
    # 2. Hard $1,000.00 Account Ceiling Assertion Threshold
    # -----------------------------------------------------------------------
    def test_risk_guard_exact_1000_threshold(self):
        """Verify assert_total_cash_risk strictly permits <= $1,000.00 and rejects $1,000.01."""
        # Exact $1,000.00 total risk passes
        try:
            self.guard.assert_total_cash_risk(1000.00, 0.00)
            self.guard.assert_total_cash_risk(500.00, 500.00)
            self.guard.assert_total_cash_risk(0.00, 1000.00)
        except RiskAssertionError:
            self.fail("assert_total_cash_risk raised unexpectedly on exactly $1,000.00!")

        # $1,000.01 total risk fails immediately
        with self.assertRaises(RiskAssertionError):
            self.guard.assert_total_cash_risk(1000.01, 0.00)

        with self.assertRaises(RiskAssertionError):
            self.guard.assert_total_cash_risk(500.01, 500.00)

        with self.assertRaises(RiskAssertionError):
            self.guard.assert_total_cash_risk(0.01, 1000.00)

    # -----------------------------------------------------------------------
    # 3. -$150.00 Circuit Breaker Trip Timing & Liquidations
    # -----------------------------------------------------------------------
    def test_risk_guard_circuit_breaker_trip_timing_and_closing_orders(self):
        """Stress-test circuit breaker at -$149.99, -$150.00, closing order exemption, and daily reset."""
        # 3A. -$149.99 total loss: Circuit breaker NOT tripped
        self.guard.update_daily_pnl(realized_delta=-100.00, unrealized_val=-49.99)
        active, _ = self.guard.check_circuit_breakers()
        self.assertFalse(active)
        can_open, _ = self.guard.can_allocate_csp(strike=5.00, contracts=1)
        self.assertTrue(can_open)

        # 3B. -$150.00 total loss: Circuit breaker TRIPPED
        self.guard.update_daily_pnl(realized_delta=0.00, unrealized_val=-50.00)
        active, reason = self.guard.check_circuit_breakers()
        self.assertTrue(active)
        self.assertIn("Circuit breaker active", reason)

        # Opening orders REJECTED under active circuit breaker
        can_open_after, _ = self.guard.can_allocate_csp(strike=5.00, contracts=1)
        self.assertFalse(can_open_after)

        opening_order = {
            "ref_id": "ord-open-blocked",
            "quantity": 1,
            "strike": 5.00,
            "strategy_type": "csp",
            "legs": [{"side": "sell", "option_type": "put", "position_effect": "open"}],
        }
        with self.assertRaises(RiskAssertionError):
            self.guard.validate_order(opening_order)

        # Closing order PERMITTED under active circuit breaker to de-risk portfolio
        closing_order = {
            "ref_id": "ord-close-allowed",
            "quantity": 1,
            "strike": 5.00,
            "strategy_type": "csp",
            "legs": [{"side": "buy", "option_type": "put", "position_effect": "close"}],
        }
        self.assertTrue(self.guard.validate_order(closing_order))

        # 3C. Daily session reset restores normal operations
        self.guard.reset_daily_stats()
        self.assertFalse(self.guard.circuit_breaker_active)
        self.assertEqual(self.guard.daily_realized_pnl, 0.00)
        self.assertEqual(self.guard.daily_unrealized_pnl, 0.00)
        can_open_reset, _ = self.guard.can_allocate_csp(strike=5.00, contracts=1)
        self.assertTrue(can_open_reset)

    # -----------------------------------------------------------------------
    # 4. Simultaneous Thread Concurrency (32 Threads Lock/Release)
    # -----------------------------------------------------------------------
    def test_risk_guard_simultaneous_thread_concurrency_32_threads(self):
        """Stress-test 32 threads competing for cash locks and releasing them under race conditions."""
        errors = []

        def worker_task(thread_id: int):
            try:
                for cycle in range(10):
                    ref = f"ord-race-t{thread_id}-c{cycle}"
                    order = {
                        "ref_id": ref,
                        "quantity": 1,
                        "strike": 2.00,  # $200.00 cash requirement
                        "strategy_type": "csp",
                        "legs": [{"side": "sell", "option_type": "put", "strike_price": 2.00, "position_effect": "open"}],
                    }
                    try:
                        locked = self.guard.lock_collateral_for_order(order)
                        if locked:
                            # State invariant check inside active lock
                            state = self.guard.get_risk_budget_state()
                            if state["locked_cash"] > 1000.00 + 1e-4:
                                errors.append(f"T{thread_id}: Over-allocation detected: ${state['locked_cash']:.2f}")
                            if state["available_cash"] < -1e-4:
                                errors.append(f"T{thread_id}: Negative available cash: ${state['available_cash']:.2f}")

                            # Release collateral
                            self.guard.release_collateral_for_fill({"order_ref_id": ref})
                    except RiskAssertionError:
                        # Expected rejection when total risk reaches $1,000 ceiling
                        pass
            except Exception as e:
                errors.append(f"Thread {thread_id} crashed: {e}")

        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(worker_task, i) for i in range(32)]
            for f in as_completed(futures):
                f.result()

        self.assertEqual(errors, [], f"Concurrency race errors in RiskGuard: {errors}")
        # Final invariant: all locks released, locked cash == 0, available cash == 1000
        self.assertAlmostEqual(self.guard.locked_cash, 0.00, places=2)
        self.assertAlmostEqual(self.guard.get_available_cash(), 1000.00, places=2)

    # -----------------------------------------------------------------------
    # 5. Quarter-Kelly Dynamic Sizing Clamping & Invariants
    # -----------------------------------------------------------------------
    def test_risk_guard_quarter_kelly_edge_cases(self):
        """Stress-test Quarter-Kelly position sizing across negative/zero edge and clamp boundaries."""
        # 5A. Zero Edge: pop=0.50, b_ratio=1.0 -> edge = 0.5*1 - 0.5 = 0.0 -> returns 0.0
        self.assertEqual(self.guard.compute_quarter_kelly_size(0.50, 1.0, 1000.0), 0.0)

        # 5B. Negative Edge: pop=0.30, b_ratio=1.0 -> edge = -0.40 -> returns 0.0
        self.assertEqual(self.guard.compute_quarter_kelly_size(0.30, 1.0, 1000.0), 0.0)

        # 5C. Positive edge but available budget < $100.00 -> returns 0.0
        self.assertEqual(self.guard.compute_quarter_kelly_size(0.80, 2.0, 99.99), 0.0)

        # 5D. High Edge Upper Clamping: raw size > $250.00 -> clamped to $250.00
        # pop=0.90, b=5.0 -> edge = 4.4 / 5.0 = 0.88; f_q = 0.22; raw = 0.22 * 1000 = $220.00 (within clamp)
        # pop=0.95, b=10.0 -> edge = 9.45 / 10 = 0.945; f_q = 0.236; on $2000 budget raw = $472 -> clamped to $250.00
        size_high = self.guard.compute_quarter_kelly_size(0.95, 10.0, 2000.0)
        self.assertEqual(size_high, 250.00)

        # 5E. Low Edge Lower Clamping: raw size < $100.00 -> clamped to $100.00 (if budget >= $100)
        # pop=0.55, b=1.0 -> edge = 0.10; f_q = 0.025; raw = 0.025 * 500 = $12.50 -> clamped to $100.00
        size_low = self.guard.compute_quarter_kelly_size(0.55, 1.0, 500.0)
        self.assertEqual(size_low, 100.00)

        # 5F. Defensive inputs: pop=0, pop=1, b=0, negative numbers, None
        self.assertEqual(self.guard.compute_quarter_kelly_size(0.0, 1.0, 1000.0), 0.0)
        self.assertEqual(self.guard.compute_quarter_kelly_size(1.0, 1.0, 1000.0), 0.0)
        self.assertEqual(self.guard.compute_quarter_kelly_size(0.70, 0.0, 1000.0), 0.0)
        self.assertEqual(self.guard.compute_quarter_kelly_size(-0.5, 1.0, 1000.0), 0.0)


if __name__ == "__main__":
    unittest.main()
