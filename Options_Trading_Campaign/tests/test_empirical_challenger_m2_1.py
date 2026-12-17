#!/usr/bin/env python3
"""
Empirical Challenge & Invariant Stress Test Suite for GPUOptionsPricer (Milestone 2).
Author: challenger_m2_1 (teamwork_preview_challenger)

Adversarial Stress Dimensions:
1. 5M Paths CUDA Benchmark Latency (<120 ms hard gate) over repeated warmup/trials.
2. Monte Carlo Accuracy vs Analytical Black-Scholes across ATM, ITM, OTM (<0.5% relative error).
3. Exact Black-Scholes Put-Call Parity across dense multidimensional grid (<10^-6 absolute residual).
4. American Put Invariants: V_American >= V_European across moneyness S/K in [0.8, 1.2] and V_American >= max(0, K-S).
5. Autograd Greeks Invariants:
   - Delta in (0, 1) for call, Delta in (-1, 0) for put
   - Delta_call - Delta_put == 1.0
   - Gamma > 0
   - Vega >= 0
   - Theta <= 0
6. Adversarial Boundaries: Feller violation in Heston, high jump rate in Merton, short DTE, extreme moneyness.
"""

import math
import time
import unittest
import torch

from gpu_options_pricer import GPUOptionsPricer, PricingEngineConfig, PricingResult


class TestEmpiricalChallengerM2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pricer = GPUOptionsPricer(device="cuda")
        print(f"\n=======================================================")
        print(f"[EMPIRICAL CHALLENGER] Testing on: {cls.pricer.device} ({cls.pricer.device_name})")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(cls.pricer.device)
            print(f"Device: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB | SM: {props.major}.{props.minor}")
        print(f"=======================================================\n")

    # -------------------------------------------------------------------------
    # Pillar 1: Benchmark 5,000,000 Monte Carlo paths on CUDA (< 120 ms)
    # -------------------------------------------------------------------------
    def test_pillar_1_benchmark_5m_paths_latency_strictly_under_120ms(self):
        """Verify that 5,000,000 paths execute in strictly < 120 ms across multiple runs."""
        self.assertTrue(self.pricer.is_cuda, "CUDA must be available for RTX 4080 benchmark")

        S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

        # Warmup pass
        _ = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="call", paths=5_000_000, model="gbm", antithetic=True
        )
        torch.cuda.synchronize()

        latencies = []
        num_trials = 5
        for trial in range(num_trials):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = self.pricer.price_monte_carlo(
                spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
                option_type="call", paths=5_000_000, model="gbm", antithetic=True
            )
            torch.cuda.synchronize()
            t_elapsed = (time.perf_counter() - t0) * 1000.0
            latencies.append(t_elapsed)
            self.assertEqual(res.paths, 5_000_000)

        min_lat = min(latencies)
        max_lat = max(latencies)
        avg_lat = sum(latencies) / len(latencies)

        print(f"[BENCHMARK 5M PATHS] Trials: {latencies}")
        print(f"[BENCHMARK 5M PATHS] Min: {min_lat:.2f} ms | Avg: {avg_lat:.2f} ms | Max: {max_lat:.2f} ms")

        # Hard constraint: every trial must be strictly under 120 ms
        self.assertLess(max_lat, 120.0, f"Maximum latency {max_lat:.2f} ms exceeded 120 ms ceiling!")
        self.assertLess(avg_lat, 50.0, f"Average latency {avg_lat:.2f} ms unexpectedly slow on RTX 4080!")

    # -------------------------------------------------------------------------
    # Pillar 2: MC Pricing Error vs Analytical Black-Scholes (< 0.5%)
    # -------------------------------------------------------------------------
    def test_pillar_2_mc_pricing_error_vs_analytical_bs_across_moneyness(self):
        """
        Verify relative pricing error vs Analytical Black-Scholes across:
        - ITM (S/K = 1.20, 1.10)
        - ATM (S/K = 1.00)
        - OTM (S/K = 0.90, 0.85)
        Must be strictly < 0.5% relative error for non-penny options.
        """
        test_cases = [
            # (name, spot, strike, T, r, sigma, option_type)
            ("Deep ITM Call", 120.0, 100.0, 0.5, 0.05, 0.25, "call"),
            ("ITM Call", 110.0, 100.0, 1.0, 0.04, 0.20, "call"),
            ("ATM Call", 100.0, 100.0, 1.0, 0.05, 0.20, "call"),
            ("OTM Call", 90.0, 100.0, 0.75, 0.05, 0.22, "call"),
            ("Deep ITM Put", 80.0, 100.0, 0.5, 0.05, 0.25, "put"),
            ("ITM Put", 90.0, 100.0, 1.0, 0.04, 0.20, "put"),
            ("ATM Put", 100.0, 100.0, 1.0, 0.05, 0.20, "put"),
            ("OTM Put", 110.0, 100.0, 0.75, 0.05, 0.22, "put"),
        ]

        for name, S, K, T, r, sigma, opt_type in test_cases:
            res_bs = self.pricer.price_black_scholes_analytical(
                spot=S, strike=K, dte_years=T, risk_free_rate=r, iv=sigma, option_type=opt_type
            )
            res_mc = self.pricer.price_monte_carlo(
                spot=S, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
                option_type=opt_type, paths=5_000_000, model="gbm", antithetic=True, seed=1234
            )

            abs_err = abs(res_mc.price - res_bs.price)
            rel_err_pct = (abs_err / res_bs.price) * 100.0

            print(f"[ACCURACY 5M MC] {name:15s} | BS: ${res_bs.price:8.5f} | MC: ${res_mc.price:8.5f} | AbsErr: ${abs_err:.5f} | RelErr: {rel_err_pct:.4f}%")

            self.assertLess(
                rel_err_pct, 0.50,
                f"{name} relative error {rel_err_pct:.4f}% exceeded 0.5% threshold (BS={res_bs.price}, MC={res_mc.price})"
            )

    # -------------------------------------------------------------------------
    # Pillar 3: Verify Black-Scholes Put-Call Parity (< 10^-6)
    # -------------------------------------------------------------------------
    def test_pillar_3_black_scholes_put_call_parity_dense_grid(self):
        """
        Verify Black-Scholes Put-Call Parity:
        C - P = S * exp(-q*T) - K * exp(-r*T)
        with absolute residual strictly < 10^-6 across a dense grid of parameters.
        """
        spots = [10.0, 50.0, 100.0, 250.0]
        strikes = [10.0, 50.0, 100.0, 250.0]
        maturities = [0.05, 0.25, 0.5, 1.0, 2.0]
        rates = [0.01, 0.05, 0.10]
        vols = [0.10, 0.25, 0.50]
        divs = [0.0, 0.02]

        max_residual = 0.0
        count = 0

        for S in spots:
            for K in strikes:
                for T in maturities:
                    for r in rates:
                        for sigma in vols:
                            for q in divs:
                                call_price, _ = self.pricer.black_scholes_analytical(
                                    S=S, K=K, T=T, r=r, sigma=sigma, option_type="call", q=q
                                )
                                put_price, _ = self.pricer.black_scholes_analytical(
                                    S=S, K=K, T=T, r=r, sigma=sigma, option_type="put", q=q
                                )

                                expected_diff = S * math.exp(-q * T) - K * math.exp(-r * T)
                                actual_diff = call_price - put_price
                                residual = abs(actual_diff - expected_diff)

                                if residual > max_residual:
                                    max_residual = residual

                                count += 1
                                self.assertLess(
                                    residual, 1e-6,
                                    f"Parity violated at S={S}, K={K}, T={T}, r={r}, sigma={sigma}, q={q}: residual={residual:.2e}"
                                )

        print(f"[PARITY GRID] Tested {count} parameter combinations. Maximum residual: {max_residual:.2e}")
        self.assertLess(max_residual, 1e-6, f"Maximum parity residual {max_residual:.2e} >= 10^-6")

    # -------------------------------------------------------------------------
    # Pillar 4: American Put Invariant: V_American >= V_European (S/K in [0.8, 1.2])
    # -------------------------------------------------------------------------
    def test_pillar_4_american_put_invariants_across_moneyness(self):
        """
        Verify American Put Invariants across S/K in [0.8, 1.2]:
        1. V_American Put >= V_European Put
        2. V_American Put >= max(0, K - S) (immediate intrinsic value)
        3. For ITM puts (S/K < 1.0), early exercise premium is strictly positive.
        """
        K = 100.0
        moneyness_levels = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
        T = 0.5
        r = 0.05
        sigma = 0.25
        paths = 100_000

        for m in moneyness_levels:
            S = K * m
            intrinsic = max(0.0, K - S)

            res_amer = self.pricer.price_american_lsm(
                spot=S, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
                option_type="put", steps=50, paths=paths, basis_degree=3, seed=42
            )

            res_euro = self.pricer.price_black_scholes_analytical(
                spot=S, strike=K, dte_years=T, risk_free_rate=r, iv=sigma, option_type="put"
            )

            print(
                f"[AMERICAN PUT LSM] S/K={m:4.2f} (S=${S:5.1f}) | "
                f"Amer: ${res_amer.price:7.4f} | Euro BS: ${res_euro.price:7.4f} | "
                f"Intrinsic: ${intrinsic:6.2f} | Early Prem: ${res_amer.early_exercise_premium:6.4f}"
            )

            # Invariant 1: American Put >= European Put (Required by Mission)
            self.assertGreaterEqual(
                res_amer.price, res_euro.price - 1e-4,
                f"American Put price {res_amer.price} < European Put price {res_euro.price} for S/K={m}"
            )

            # Invariant 2: Early exercise premium must be non-negative
            self.assertGreaterEqual(
                res_amer.early_exercise_premium, 0.0,
                f"Early exercise premium negative: {res_amer.early_exercise_premium} for S/K={m}"
            )

            # For ITM puts (S/K <= 0.95), verify early exercise premium is positive
            if m <= 0.95:
                self.assertGreater(
                    res_amer.early_exercise_premium, 0.01,
                    f"Early exercise premium not positive for ITM S/K={m}: {res_amer.early_exercise_premium}"
                )

    def test_pillar_4b_american_put_intrinsic_floor_stress(self):
        """
        Stress-test fundamental no-arbitrage boundary: V_American >= max(0, K - S_0).
        An American option holder has the right to exercise at t=0 immediately.
        Any price below intrinsic value creates an instant arbitrage opportunity.
        """
        # Deep ITM Put: S0 = 10.0, K = 50.0 -> Intrinsic = 40.0
        res_deep = self.pricer.price_american_lsm(
            spot=10.0, strike=50.0, dte_years=0.5, risk_free_rate=0.05, iv=0.20,
            option_type="put", steps=20, paths=50_000, seed=42
        )
        print(f"\n[INTRINSIC FLOOR STRESS] Deep ITM Put: S=10, K=50 | Price=${res_deep.price:.5f} | Intrinsic=$40.00")
        self.assertGreaterEqual(
            res_deep.price, 40.0,
            f"American Put price {res_deep.price} is strictly below immediate intrinsic value $40.00!"
        )

    # -------------------------------------------------------------------------
    # Pillar 5: Autograd Greeks Invariants
    # -------------------------------------------------------------------------
    def test_pillar_5_autograd_greeks_invariants_calls_and_puts(self):
        """
        Verify Autograd Greeks invariants across moneyness:
        - Call Delta in (0, 1)
        - Put Delta in (-1, 0)
        - Delta Parity: Delta_call - Delta_put ≈ 1.0 (with no dividend)
        - Gamma > 0 (strictly positive convexity)
        - Vega >= 0 (strictly positive volatility sensitivity for T > 0)
        - Theta <= 0 (negative time decay for standard calls and ATM options)
        """
        test_cases = [
            (80.0, 100.0, "OTM Call / ITM Put"),
            (100.0, 100.0, "ATM Call / ATM Put"),
            (120.0, 100.0, "ITM Call / OTM Put"),
        ]

        T = 0.5
        r = 0.05
        sigma = 0.20
        paths = 1_000_000

        for S0, K, label in test_cases:
            greeks_call = self.pricer.autograd_greeks(
                S0=S0, K=K, T=T, r=r, sigma=sigma, option_type="call", paths=paths, seed=42
            )
            greeks_put = self.pricer.autograd_greeks(
                S0=S0, K=K, T=T, r=r, sigma=sigma, option_type="put", paths=paths, seed=42
            )

            print(f"\n[AUTOGRAD GREEKS CHECK] {label} (S={S0}, K={K}):")
            print(f"  Call: Delta={greeks_call['delta']:.5f}, Gamma={greeks_call['gamma']:.5f}, Vega={greeks_call['vega']:.5f}, Theta={greeks_call['theta']:.5f}, Rho={greeks_call['rho']:.5f}")
            print(f"  Put:  Delta={greeks_put['delta']:.5f}, Gamma={greeks_put['gamma']:.5f}, Vega={greeks_put['vega']:.5f}, Theta={greeks_put['theta']:.5f}, Rho={greeks_put['rho']:.5f}")

            # Call Delta in (0, 1)
            self.assertGreater(greeks_call["delta"], 0.0, f"Call Delta <= 0 for {label}")
            self.assertLess(greeks_call["delta"], 1.0, f"Call Delta >= 1 for {label}")

            # Put Delta in (-1, 0)
            self.assertGreater(greeks_put["delta"], -1.0, f"Put Delta <= -1 for {label}")
            self.assertLess(greeks_put["delta"], 0.0, f"Put Delta >= 0 for {label}")

            # Delta relationship: Delta_call - Delta_put should be close to 1.0
            delta_diff = greeks_call["delta"] - greeks_put["delta"]
            self.assertAlmostEqual(
                delta_diff, 1.0, delta=0.03,
                msg=f"Delta call - put = {delta_diff}, expected ~1.0 for {label}"
            )

            # Gamma > 0 for both call and put
            self.assertGreater(greeks_call["gamma"], 0.0, f"Call Gamma <= 0 for {label}")
            self.assertGreater(greeks_put["gamma"], 0.0, f"Put Gamma <= 0 for {label}")

            # Vega >= 0 for both
            self.assertGreater(greeks_call["vega"], 0.0, f"Call Vega <= 0 for {label}")
            self.assertGreater(greeks_put["vega"], 0.0, f"Put Vega <= 0 for {label}")

            # Theta <= 0 for Call
            self.assertLessEqual(greeks_call["theta"], 0.0, f"Call Theta > 0 for {label}")

    # -------------------------------------------------------------------------
    # Pillar 6: Boundary & Adversarial Stress Tests
    # -------------------------------------------------------------------------
    def test_pillar_6_boundary_stress_and_feller_violations(self):
        """
        Adversarial Boundary Stress:
        1. Heston Feller violation (2*kappa*theta < xi^2) must remain finite, non-NaN, and variance >= 0.
        2. Merton extreme jump rate (lambda = 20.0) must produce finite non-NaN prices.
        3. Near-zero DTE (T = 1e-5) must not crash or produce NaNs.
        4. Memory leak test: multiple 5M path runs do not continuously leak VRAM.
        """
        # 1. Heston Feller Violation
        # 2 * kappa * theta = 2 * 1.0 * 0.04 = 0.08
        # xi^2 = 0.6^2 = 0.36 >> 0.08 (Severe Feller violation)
        prices, vars_ = self.pricer.heston_stochastic_vol_paths(
            S0=100.0, v0=0.04, kappa=1.0, theta=0.04, xi=0.60, rho=-0.70,
            T=1.0, steps=25, paths=100_000
        )
        self.assertFalse(torch.isnan(prices).any(), "Heston price contains NaN under Feller violation")
        self.assertFalse(torch.isinf(prices).any(), "Heston price contains Inf under Feller violation")
        self.assertTrue((vars_ >= 0.0).all(), "Heston variance contains negative values despite Full Truncation")

        # 2. Merton Extreme Jump Rate
        res_merton = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=1.0, risk_free_rate=0.05, iv=0.20,
            option_type="call", paths=500_000, model="merton",
            lambda_jump=20.0, mu_j=-0.10, sigma_j=0.20
        )
        self.assertFalse(math.isnan(res_merton.price), "Merton price is NaN under extreme jumps")
        self.assertFalse(math.isinf(res_merton.price), "Merton price is Inf under extreme jumps")
        self.assertGreater(res_merton.price, 0.0)

        # 3. Near-zero DTE
        res_zero_dte = self.pricer.price_black_scholes_analytical(
            spot=105.0, strike=100.0, dte_years=1e-5, risk_free_rate=0.05, iv=0.20, option_type="call"
        )
        self.assertAlmostEqual(res_zero_dte.price, 5.0, delta=0.05)

        # 4. VRAM Stability
        if self.pricer.is_cuda:
            vram_start = torch.cuda.memory_allocated(self.pricer.device)
            for _ in range(3):
                _ = self.pricer.price_monte_carlo(
                    spot=100.0, strike=100.0, dte_years=1.0, risk_free_rate=0.05, iv=0.20,
                    option_type="call", paths=5_000_000, model="gbm"
                )
            torch.cuda.synchronize()
            vram_end = torch.cuda.memory_allocated(self.pricer.device)
            vram_growth_mb = (vram_end - vram_start) / (1024 ** 2)
            print(f"[VRAM LEAK CHECK] VRAM Growth after 3x 5M runs: {vram_growth_mb:.2f} MB")
            # Memory should not leak by more than 50MB (caching allocator may hold some pool)
            self.assertLess(vram_growth_mb, 50.0, f"VRAM leaked by {vram_growth_mb:.2f} MB!")


if __name__ == "__main__":
    unittest.main()
