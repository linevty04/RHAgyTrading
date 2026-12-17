#!/usr/bin/env python3
"""
Comprehensive Test Suite for GPUOptionsPricer (Milestone 2).
Validates Tiers 1-4 across analytical invariants, boundary stress, RTX 4080 benchmarks,
Merton Jump-Diffusion, Heston Stochastic Volatility, LSM American options,
Multi-Modal conditioning, CPU fallback, and dict-subscripting contracts.
"""

import os
import sys
import math
import time
import unittest
import torch

# Ensure campaign root and project root are on sys.path for direct execution
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
PROJECT_ROOT = os.path.dirname(CAMPAIGN_ROOT)
for path in (CAMPAIGN_ROOT, PROJECT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from gpu_options_pricer import GPUOptionsPricer, PricingEngineConfig, PricingResult


class TestGPUOptionsPricerContracts(unittest.TestCase):
    """Tests data contracts, validation, serialization, and dictionary subscripting."""

    def test_pricing_engine_config_defaults_and_validation(self):
        config = PricingEngineConfig()
        self.assertEqual(config.paths, 5_000_000)
        self.assertEqual(config.steps, 20)
        self.assertTrue(config.antithetic)
        self.assertEqual(config.model_type, "gbm")
        self.assertEqual(config.merton_lambda, 3.0)
        self.assertEqual(config.heston_kappa, 2.0)
        self.assertEqual(config.lsm_basis_degree, 3)

        # Invalid model type
        with self.assertRaises(ValueError):
            PricingEngineConfig(model_type="invalid_model")

        # Invalid paths / steps
        with self.assertRaises(ValueError):
            PricingEngineConfig(paths=0)
        with self.assertRaises(ValueError):
            PricingEngineConfig(steps=-5)

    def test_pricing_engine_config_dict_subscripting(self):
        config = PricingEngineConfig(paths=100_000, model_type="merton")
        self.assertEqual(config["paths"], 100_000)
        self.assertEqual(config["model_type"], "merton")
        self.assertIn("antithetic", config)
        self.assertIn("merton_lambda", config)
        self.assertEqual(config.get("steps"), 20)
        self.assertEqual(config.get("nonexistent_key", "default_val"), "default_val")
        self.assertIsInstance(config.to_dict(), dict)

        with self.assertRaises(KeyError):
            _ = config["invalid_key"]

    def test_pricing_result_fields_and_subscripting(self):
        res = PricingResult(
            price=10.45,
            pop=0.65,
            expected_return=4.25,
            cvar_99=350.0,
            delta=0.6368,
            gamma=0.0188,
            theta=-0.0176,
            vega=0.3752,
            rho=0.5323,
            execution_time_ms=65.2,
            paths=5_000_000,
            device="cuda:0",
            model="gbm",
            underlying_price=100.0,
            strike=100.0,
            option_type="call"
        )
        # Subscripting tests
        self.assertEqual(res["price"], 10.45)
        self.assertEqual(res["delta"], 0.6368)
        self.assertEqual(res["gamma"], 0.0188)
        self.assertEqual(res["cvar_99"], 350.0)
        self.assertEqual(res["model"], "gbm")
        self.assertIn("theta", res)
        self.assertIn("execution_time_ms", res)
        self.assertEqual(res.get("paths"), 5_000_000)
        self.assertEqual(res.get("unknown_field", 999), 999)
        self.assertIsInstance(res.to_dict(), dict)

        with self.assertRaises(KeyError):
            _ = res["non_existent_metric"]


class TestGPUOptionsPricerEngine(unittest.TestCase):
    """Comprehensive mathematical and benchmark test suite for GPUOptionsPricer."""

    @classmethod
    def setUpClass(cls):
        cls.pricer = GPUOptionsPricer(device="cuda")
        print(f"\n[TEST SUITE SETUP] Initialized on {cls.pricer.device} ({cls.pricer.device_name})")

    # -----------------------------------------------------------------------
    # Hardware Telemetry
    # -----------------------------------------------------------------------
    def test_hardware_status_telemetry(self):
        status = self.pricer.get_hardware_status()
        self.assertIn("device", status)
        self.assertIn("device_name", status)
        self.assertIn("is_cuda", status)
        if torch.cuda.is_available():
            self.assertTrue(status["is_cuda"])
            self.assertIn("vram_total_gb", status)
            self.assertGreater(status["vram_total_gb"], 10.0)  # RTX 4080 16GB

    # -----------------------------------------------------------------------
    # Test 1: Analytical Black-Scholes Correctness & Put-Call Parity
    # -----------------------------------------------------------------------
    def test_01_analytical_black_scholes_correctness_and_parity(self):
        S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        res_call = self.pricer.price_black_scholes_analytical(S0, K, T, r, sigma, "call")
        res_put = self.pricer.price_black_scholes_analytical(S0, K, T, r, sigma, "put")

        # Standard benchmark values: Call = 10.45058, Put = 5.57353
        self.assertAlmostEqual(res_call.price, 10.45058, places=4)
        self.assertAlmostEqual(res_put.price, 5.57353, places=4)

        # Greeks correctness
        self.assertAlmostEqual(res_call.delta, 0.63683, places=4)
        self.assertAlmostEqual(res_put.delta, -0.36317, places=4)
        self.assertAlmostEqual(res_call.gamma, 0.01876, places=4)
        self.assertAlmostEqual(res_put.gamma, 0.01876, places=4)
        self.assertAlmostEqual(res_call.vega, 0.37524, places=4)
        self.assertAlmostEqual(res_put.vega, 0.37524, places=4)
        self.assertAlmostEqual(res_call.theta, -0.01757, places=4)
        self.assertAlmostEqual(res_call.rho, 0.53232, places=4)

        # Delta relationship: Delta_call - Delta_put = 1.0
        self.assertAlmostEqual(res_call.delta - res_put.delta, 1.0, places=5)

        # Put-Call Parity: C - P = S - K * exp(-r*T)
        parity_diff = (res_call.price - res_put.price) - (S0 - K * math.exp(-r * T))
        self.assertAlmostEqual(parity_diff, 0.0, places=5)

        # Boundary stress: 0 DTE intrinsic collapse
        res_0dte_itm = self.pricer.price_black_scholes_analytical(105.0, 100.0, 0.0, 0.05, 0.20, "call")
        res_0dte_otm = self.pricer.price_black_scholes_analytical(95.0, 100.0, 0.0, 0.05, 0.20, "call")
        self.assertEqual(res_0dte_itm.price, 5.0)
        self.assertEqual(res_0dte_otm.price, 0.0)

        # Deep OTM non-negative zero clamp
        res_deep_otm = self.pricer.price_black_scholes_analytical(50.0, 150.0, 0.1, 0.05, 0.10, "call")
        self.assertGreaterEqual(res_deep_otm.price, 0.0)

    # -----------------------------------------------------------------------
    # Test 2: 5M Monte Carlo Paths on RTX 4080 Matches BS (<0.5% Error)
    # -----------------------------------------------------------------------
    def test_02_five_million_mc_paths_accuracy_under_half_percent(self):
        S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        bs_ref = 10.45058

        res = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="call", paths=5_000_000, model="gbm", antithetic=True
        )

        rel_error = abs(res.price - bs_ref) / bs_ref * 100.0
        print(f"\n[MC 5M ACCURACY] BS Ref: ${bs_ref:.5f} | MC: ${res.price:.5f} | Error: {rel_error:.4f}% | Paths: {res.paths}")

        self.assertLess(rel_error, 0.5, f"Pricing error {rel_error:.4f}% exceeded 0.5% threshold!")
        if self.pricer.is_cuda:
            self.assertEqual(res.paths, 5_000_000)
            self.assertEqual(res.device, "cuda")

    # -----------------------------------------------------------------------
    # Test 3: Benchmark Verification: 5M Paths Executed in <120ms on CUDA
    # -----------------------------------------------------------------------
    def test_03_benchmark_five_million_paths_latency_under_120ms(self):
        if not self.pricer.is_cuda:
            self.skipTest("CUDA required for 5M paths <120ms latency benchmark")

        S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

        # Run benchmark
        res = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="call", paths=5_000_000, model="gbm", antithetic=True
        )

        print(f"\n[BENCHMARK LATENCY] 5M Paths Latency: {res.execution_time_ms:.2f} ms on {self.pricer.device_name}")
        self.assertLess(res.execution_time_ms, 120.0, f"Latency {res.execution_time_ms:.2f}ms exceeded 120ms ceiling!")

    # -----------------------------------------------------------------------
    # Test 4: Autograd Greeks Mathematical Invariants
    # -----------------------------------------------------------------------
    def test_04_autograd_greeks_mathematical_invariants(self):
        S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        paths = 1_000_000 if self.pricer.is_cuda else 100_000

        ag = self.pricer.compute_greeks(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="call", method="autograd", paths=paths
        )

        print(f"\n[AUTOGRAD GREEKS] Delta: {ag['delta']:.5f}, Gamma: {ag['gamma']:.5f}, Vega: {ag['vega']:.5f}, Theta: {ag['theta']:.5f}, Rho: {ag['rho']:.5f}")

        # Invariant 1: Delta in (0, 1) for calls
        self.assertGreater(ag["delta"], 0.0)
        self.assertLess(ag["delta"], 1.0)

        # Invariant 2: Gamma convexity > 0
        self.assertGreater(ag["gamma"], 0.0)

        # Invariant 3: Vega non-negativity >= 0
        self.assertGreaterEqual(ag["vega"], 0.0)

        # Invariant 4: Theta decay <= 0
        self.assertLessEqual(ag["theta"], 0.0)

        # Invariant 5: Rho sensitivity > 0
        self.assertGreater(ag["rho"], 0.0)

        # Precision comparison with analytical Black-Scholes
        self.assertAlmostEqual(ag["delta"], 0.6368, delta=0.015)
        self.assertAlmostEqual(ag["gamma"], 0.0188, delta=0.005)
        self.assertAlmostEqual(ag["vega"], 0.3752, delta=0.015)
        self.assertAlmostEqual(ag["theta"], -0.0176, delta=0.005)

    # -----------------------------------------------------------------------
    # Test 5: Longstaff-Schwartz LSM American Put Premium Invariant
    # -----------------------------------------------------------------------
    def test_05_longstaff_schwartz_american_put_premium_invariant(self):
        # Longstaff & Schwartz (2001) in-the-money test: S0=36, K=40, T=1.0, r=0.06, sigma=0.20
        S0, K, T, r, sigma = 36.0, 40.0, 1.0, 0.06, 0.20
        paths = 100_000 if self.pricer.is_cuda else 20_000

        res_amer = self.pricer.price_american_lsm(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="put", steps=50, paths=paths, basis_degree=3
        )

        res_euro = self.pricer.price_black_scholes_analytical(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma, option_type="put"
        )

        print(f"\n[LSM AMERICAN PUT] American: ${res_amer.price:.4f} | European BS: ${res_euro.price:.4f} | Early Exercise Prem: ${res_amer.early_exercise_premium:.4f}")

        # Invariant: V_American Put >= V_European Put
        self.assertGreaterEqual(res_amer.price, res_euro.price)
        # Deep ITM early exercise premium must be strictly positive (> $0.20)
        self.assertGreater(res_amer.early_exercise_premium, 0.20)

    # -----------------------------------------------------------------------
    # Test 6: Merton Jump-Diffusion Sensitivity
    # -----------------------------------------------------------------------
    def test_06_merton_jump_diffusion_tail_sensitivity(self):
        # Deep OTM Call: S0=100, K=130, T=0.5, r=0.05, sigma=0.20
        S0, K_otm, T, r, sigma = 100.0, 130.0, 0.5, 0.05, 0.20
        paths = 500_000 if self.pricer.is_cuda else 50_000

        res_low_jump = self.pricer.price_monte_carlo(
            spot=S0, strike=K_otm, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="call", paths=paths, model="merton",
            lambda_jump=0.1, mu_j=-0.05, sigma_j=0.15, seed=42
        )

        res_high_jump = self.pricer.price_monte_carlo(
            spot=S0, strike=K_otm, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="call", paths=paths, model="merton",
            lambda_jump=5.0, mu_j=-0.05, sigma_j=0.15, seed=42
        )

        print(f"\n[MERTON SENSITIVITY] Low Jump (lambda=0.1): ${res_low_jump.price:.4f} | High Jump (lambda=5.0): ${res_high_jump.price:.4f}")

        # High jump arrival increases heavy tail probability and OTM call value
        self.assertGreater(res_high_jump.price, res_low_jump.price)
        self.assertGreater(res_high_jump.price, res_low_jump.price * 2.0)

    # -----------------------------------------------------------------------
    # Test 7: Heston Stochastic Volatility Mean Reversion Dynamics
    # -----------------------------------------------------------------------
    def test_07_heston_stochastic_volatility_mean_reversion_dynamics(self):
        # Initial variance v0=0.16 (40% vol), long term theta=0.04 (20% vol)
        S0, v0, theta, xi, rho = 100.0, 0.16, 0.04, 0.30, -0.70
        T, steps = 0.5, 40
        paths = 200_000 if self.pricer.is_cuda else 20_000

        # Fast mean reversion (kappa = 5.0) vs slow mean reversion (kappa = 0.5)
        _, var_paths_fast = self.pricer.heston_stochastic_vol_paths(
            S0=S0, v0=v0, kappa=5.0, theta=theta, xi=xi, rho=rho, T=T, steps=steps, paths=paths
        )
        _, var_paths_slow = self.pricer.heston_stochastic_vol_paths(
            S0=S0, v0=v0, kappa=0.5, theta=theta, xi=xi, rho=rho, T=T, steps=steps, paths=paths
        )

        terminal_var_fast = var_paths_fast[-1].mean().item()
        terminal_var_slow = var_paths_slow[-1].mean().item()

        print(f"\n[HESTON MEAN REVERSION] Target theta={theta:.2f} | Fast Kappa=5.0 Var={terminal_var_fast:.4f} | Slow Kappa=0.5 Var={terminal_var_slow:.4f}")

        # Stronger mean reversion pulls terminal variance significantly closer to theta (0.04)
        dist_fast = abs(terminal_var_fast - theta)
        dist_slow = abs(terminal_var_slow - theta)
        self.assertLess(dist_fast, dist_slow)

        # Variance must be strictly non-negative (Full Truncation guarantee)
        self.assertTrue((var_paths_fast >= 0.0).all())
        self.assertTrue((var_paths_slow >= 0.0).all())

    # -----------------------------------------------------------------------
    # Test 8: Multi-Modal Conditioning: Sentiment & OFI Shifts POP and EV
    # -----------------------------------------------------------------------
    def test_08_multi_modal_conditioning_pop_and_ev_shift(self):
        # Call option candidate: strike=105, spot=100
        contract_mock = {
            "strike_price": 105.0,
            "option_type": "call",
            "dte_days": 90
        }
        paths = 500_000 if self.pricer.is_cuda else 50_000

        # Neutral condition: sentiment = 0.0, OFI = 0.0
        res_neutral = self.pricer.evaluate_candidate(
            option_contract=contract_mock,
            spot_price=100.0,
            sentiment_score=0.0,
            ofi_metric=0.0,
            paths=paths
        )

        # Bullish condition: high catalyst sentiment (2.5) + positive buy OFI (0.8)
        res_bullish = self.pricer.evaluate_candidate(
            option_contract=contract_mock,
            spot_price=100.0,
            sentiment_score=2.5,
            ofi_metric=0.8,
            paths=paths
        )

        print(f"\n[MULTI-MODAL CANDIDATE] Neutral: Price=${res_neutral.price:.3f}, POP={res_neutral.pop:.3f}, EV={res_neutral.expected_return}%")
        print(f"[MULTI-MODAL CANDIDATE] Bullish: Price=${res_bullish.price:.3f}, POP={res_bullish.pop:.3f}, EV={res_bullish.expected_return}%")

        # Positive sentiment and positive OFI increase call option POP and EV
        self.assertGreater(res_bullish.pop, res_neutral.pop)
        self.assertGreater(res_bullish.price, res_neutral.price)

    # -----------------------------------------------------------------------
    # Test 9: Robust CPU Fallback Verification
    # -----------------------------------------------------------------------
    def test_09_cpu_fallback_execution_and_accuracy(self):
        pricer_cpu = GPUOptionsPricer(device="cpu")
        self.assertEqual(pricer_cpu.device.type, "cpu")
        self.assertFalse(pricer_cpu.is_cuda)

        # Test CPU Monte Carlo execution
        t0 = time.perf_counter()
        res_cpu = pricer_cpu.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.20,
            option_type="call", paths=100_000
        )
        cpu_time_ms = (time.perf_counter() - t0) * 1000.0

        print(f"\n[CPU FALLBACK] Price: ${res_cpu.price:.4f} | Latency: {cpu_time_ms:.2f} ms | Device: {res_cpu.device}")

        # Must execute cleanly and fast (<500ms)
        self.assertEqual(res_cpu.device, "cpu")
        self.assertGreater(res_cpu.price, 0.0)
        self.assertLess(cpu_time_ms, 500.0)

        # Compare to analytical BS price
        res_bs = pricer_cpu.price_black_scholes_analytical(
            spot=100.0, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.20, option_type="call"
        )
        rel_err = abs(res_cpu.price - res_bs.price) / res_bs.price * 100.0
        self.assertLess(rel_err, 1.0, f"CPU pricing error {rel_err:.2f}% exceeded 1.0% tolerance")

    # -----------------------------------------------------------------------
    # Test 10: Risk Metrics (POP, EV, VaR 99%, CVaR 99%)
    # -----------------------------------------------------------------------
    def test_10_risk_metrics_cash_secured_put(self):
        # CSP on SOFI: strike=9.50, premium=0.40, collateral=950.0
        terminal_prices = torch.normal(mean=10.0, std=1.0, size=(100_000,), device=self.pricer.device)
        metrics = self.pricer.compute_risk_metrics(
            terminal_prices=terminal_prices,
            K=9.50,
            premium=0.40,
            option_type="csp",
            collateral=950.0
        )

        self.assertIn("pop", metrics)
        self.assertIn("expected_value_dollars", metrics)
        self.assertIn("var_99_dollars", metrics)
        self.assertIn("cvar_99_dollars", metrics)
        self.assertGreaterEqual(metrics["pop"], 0.60)
        self.assertGreaterEqual(metrics["cvar_99_dollars"], metrics["var_99_dollars"])
        self.assertGreaterEqual(metrics["var_99_dollars"], metrics["var_95_dollars"])

    # -----------------------------------------------------------------------
    # Test 11: Deep ITM American Put Intrinsic Lower Bound (V_Amer >= Intrinsic)
    # -----------------------------------------------------------------------
    def test_11_deep_itm_american_put_intrinsic_lower_bound(self):
        """Verify deep ITM American put intrinsic lower bound (V_Amer >= Intrinsic)."""
        S0, K, T, r, sigma = 10.0, 50.0, 0.5, 0.05, 0.20
        res = self.pricer.price_american_lsm(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="put", paths=50_000, seed=42
        )
        intrinsic = K - S0  # $40.00
        self.assertGreaterEqual(
            res.price, intrinsic,
            f"Arbitrage violation: American put price ${res.price:.5f} < intrinsic floor ${intrinsic:.2f}"
        )
        self.assertGreaterEqual(res.early_exercise_premium, 0.0)

        # Extreme boundary: S0=5.0, K=50.0 (intrinsic=$45.00)
        res_deep = self.pricer.price_american_lsm(
            spot=5.0, strike=50.0, dte_years=1.0, risk_free_rate=0.08, iv=0.25,
            option_type="put", paths=50_000, seed=42
        )
        self.assertGreaterEqual(res_deep.price, 45.0)

        # Mandated challenger case: S0=80.0, K=100.0 (intrinsic=$20.00)
        res_80 = self.pricer.price_american_lsm(
            spot=80.0, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.25,
            option_type="put", steps=50, paths=50_000, seed=42
        )
        self.assertGreaterEqual(
            res_80.price, 20.0,
            f"Arbitrage violation: American put price ${res_80.price:.5f} < intrinsic floor $20.00"
        )

        # Sweep across the 9 spot prices identified by Challenger Iteration 2
        for s_val in [65.0, 66.0, 67.0, 71.0, 73.0, 74.0, 75.0, 78.0, 80.0]:
            r_sweep = self.pricer.price_american_lsm(
                spot=s_val, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.25,
                option_type="put", steps=50, paths=20_000, seed=42
            )
            floor_val = 100.0 - s_val
            self.assertGreaterEqual(r_sweep.price, floor_val, f"Spot {s_val} failed intrinsic floor")

    # -----------------------------------------------------------------------
    # Test 12: Non-Zero CVaR in Monte Carlo (cvar_99 > 0.0)
    # -----------------------------------------------------------------------
    def test_12_non_zero_cvar_in_monte_carlo(self):
        """Verify non-zero CVaR in Monte Carlo (cvar_99 > 0.0) reflecting net loss tail risk."""
        res_call = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.20,
            option_type="call", paths=100_000
        )
        res_put = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.20,
            option_type="put", paths=100_000
        )
        # Long options hold debit loss downside in tail paths
        self.assertGreater(res_call.cvar_99, 0.0, "Call CVaR 99% must be positive for long option")
        self.assertGreater(res_call.var_99, 0.0, "Call VaR 99% must be positive for long option")
        self.assertGreaterEqual(res_call.cvar_99, res_call.var_99, "CVaR must be >= VaR")

        self.assertGreater(res_put.cvar_99, 0.0, "Put CVaR 99% must be positive for long option")
        self.assertGreater(res_put.var_99, 0.0, "Put VaR 99% must be positive for long option")
        self.assertGreaterEqual(res_put.cvar_99, res_put.var_99, "CVaR must be >= VaR")

    # -----------------------------------------------------------------------
    # Test 13: Finite Greeks at 0 DTE (theta is finite, no singularity)
    # -----------------------------------------------------------------------
    def test_13_zero_dte_finite_greeks_and_theta_no_singularity(self):
        """Verify finite Greeks at 0 DTE (theta is finite, not inf/nan)."""
        greeks = self.pricer.autograd_greeks(
            S0=100.0, K=100.0, T=0.0, r=0.05, sigma=0.20, option_type="call"
        )
        self.assertFalse(math.isinf(greeks["theta"]), "Autograd Theta at T=0 must not be inf")
        self.assertFalse(math.isnan(greeks["theta"]), "Autograd Theta at T=0 must not be nan")
        self.assertEqual(greeks["theta"], 0.0)
        self.assertEqual(greeks["vega"], 0.0)

        # Non-GBM Monte Carlo at 0 DTE
        res_merton = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.0, risk_free_rate=0.05, iv=0.20,
            option_type="call", model="merton", paths=10_000
        )
        self.assertTrue(math.isfinite(res_merton.theta))

        res_heston = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.0, risk_free_rate=0.05, iv=0.20,
            option_type="call", model="heston", paths=10_000
        )
        self.assertTrue(math.isfinite(res_heston.theta))

    # -----------------------------------------------------------------------
    # Test 14: Heston Pricing Matches Black-Scholes at Zero Vol-of-Vol (xi = 0)
    # -----------------------------------------------------------------------
    def test_14_heston_pricing_matches_black_scholes_at_zero_vol_of_vol(self):
        """Verify Heston Monte Carlo option pricing matches Black-Scholes within <0.5% when xi = 0."""
        S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        bs_call = self.pricer.price_black_scholes_analytical(S0, K, T, r, sigma, "call").price
        bs_put = self.pricer.price_black_scholes_analytical(S0, K, T, r, sigma, "put").price

        res_h_call = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma, option_type="call",
            model="heston", paths=500_000, xi=0.0, v0=0.04, theta=0.04, rho=0.0, seed=42
        )
        res_h_put = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma, option_type="put",
            model="heston", paths=500_000, xi=0.0, v0=0.04, theta=0.04, rho=0.0, seed=42
        )

        call_err_pct = abs(res_h_call.price - bs_call) / bs_call * 100.0
        put_err_pct = abs(res_h_put.price - bs_put) / bs_put * 100.0

        self.assertLess(call_err_pct, 0.50, f"Heston call error {call_err_pct:.3f}% exceeded 0.50%")
        self.assertLess(put_err_pct, 0.50, f"Heston put error {put_err_pct:.3f}% exceeded 0.50%")

    # -----------------------------------------------------------------------
    # Test 15: condition_parameters Positional Contract Conformance
    # -----------------------------------------------------------------------
    def test_15_condition_parameters_positional_contract_conformance(self):
        """Verify condition_parameters positional contract conformance matching PROJECT.md."""
        # PROJECT.md contract: condition_parameters(self, base_mu, base_lambda, nlp_sentiment, ofi_norm)
        pos = self.pricer.condition_parameters(0.05, 3.0, 0.8, 0.5)
        kw = self.pricer.condition_parameters(base_mu=0.05, base_lambda=3.0, nlp_sentiment=0.8, ofi_norm=0.5)

        self.assertAlmostEqual(pos[0], kw[0], places=5)
        self.assertAlmostEqual(pos[1], kw[1], places=5)
        self.assertAlmostEqual(pos[2], kw[2], places=5)

        # Expected calibrations:
        # mu = 0.05 + (0.15 * 0.8 + 0.10 * 0.5) = 0.22
        # lambda = 3.0 * (1 + 1.5 * 0.5 + 0.5 * 0.8) = 6.45
        # mu_j = 0.08 * 0.5 = 0.04
        self.assertAlmostEqual(pos[0], 0.22, places=4)
        self.assertAlmostEqual(pos[1], 6.45, places=4)
        self.assertAlmostEqual(pos[2], 0.04, places=4)

    # -----------------------------------------------------------------------
    # Test 16: Dynamic Market IV Extraction in evaluate_candidate
    # -----------------------------------------------------------------------
    def test_16_dynamic_market_iv_extraction_in_evaluate_candidate(self):
        """Verify dynamic market IV extraction in evaluate_candidate."""
        candidate_high = {"strike_price": 100.0, "option_type": "call", "dte_days": 30, "implied_volatility": 0.60}
        candidate_low = {"strike_price": 100.0, "option_type": "call", "dte_days": 30, "implied_volatility": 0.15}

        res_high = self.pricer.evaluate_candidate(candidate_high, spot_price=100.0, paths=100_000)
        res_low = self.pricer.evaluate_candidate(candidate_low, spot_price=100.0, paths=100_000)

        self.assertGreater(res_high.price, res_low.price)
        self.assertGreater(res_high.price, res_low.price * 2.0)

    # -----------------------------------------------------------------------
    # Test 17: Quants Parameter Aliasing in Analytical Black-Scholes
    # -----------------------------------------------------------------------
    def test_17_quants_parameter_aliasing_in_analytical_bs(self):
        """Verify supporting standard quants aliases (S, K, T, r, sigma, q) alongside descriptive args."""
        res_alias = self.pricer.price_black_scholes_analytical(
            S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, option_type="call"
        )
        res_descriptive = self.pricer.price_black_scholes_analytical(
            spot=100.0, strike=100.0, dte_years=1.0, risk_free_rate=0.05, iv=0.20, option_type="call"
        )
        self.assertAlmostEqual(res_alias.price, res_descriptive.price, places=5)
        self.assertAlmostEqual(res_alias.delta, res_descriptive.delta, places=5)
        self.assertAlmostEqual(res_alias.gamma, res_descriptive.gamma, places=5)
        self.assertAlmostEqual(res_alias.theta, res_descriptive.theta, places=5)
        self.assertAlmostEqual(res_alias.vega, res_descriptive.vega, places=5)
        self.assertAlmostEqual(res_alias.rho, res_descriptive.rho, places=5)

    # -----------------------------------------------------------------------
    # Test 18: Risk Metrics Debit vs Credit Contract Mapping
    # -----------------------------------------------------------------------
    def test_18_risk_metrics_debit_vs_credit_mapping(self):
        """Verify contract mapping: 'put'/'long_put' to debit, 'csp'/'short_put' to credit."""
        terminal_prices = torch.full((10_000,), 100.0, device=self.pricer.device)
        # Put expiring OTM (S=100, K=90): long put loses premium debit (-100.0)
        long_put_metrics = self.pricer.compute_risk_metrics(
            terminal_prices=terminal_prices, K=90.0, premium=1.0, option_type="put"
        )
        self.assertEqual(long_put_metrics["expected_value_dollars"], -100.0)

        # CSP expiring OTM: short put keeps premium credit (+100.0)
        csp_metrics = self.pricer.compute_risk_metrics(
            terminal_prices=terminal_prices, K=90.0, premium=1.0, option_type="csp"
        )
        self.assertEqual(csp_metrics["expected_value_dollars"], 100.0)


if __name__ == "__main__":
    unittest.main()
