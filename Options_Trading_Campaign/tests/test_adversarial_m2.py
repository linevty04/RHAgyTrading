#!/usr/bin/env python3
"""
Adversarial Stress Testing Suite for GPUOptionsPricer (Milestone 2 Challenger).
Empirically stress-tests boundary limits, numerical stability, and concurrency
on NVIDIA GeForce RTX 4080 (16GB VRAM):
1. Extreme Volatility: sigma = 0.0001 (near zero) and sigma = 5.0 (hyper-volatility)
2. Extreme Expiration: 0 DTE (T -> 0) and ultra-long (T = 10.0, 30.0 years)
3. Extreme Strikes: K = 0.01 and K = 1,000,000.0
4. Feller Condition Violations: 2*kappa*theta << xi^2 (up to 1:20000 violation ratio)
5. Merton Extreme Jumps: lambda = 50.0, mu_j = -0.5, sigma_j = 0.8
6. Concurrent Multi-Threaded GPU Pricing: 8 threads submitting 1M path jobs simultaneously
7. Autograd Greeks & LSM American Put stability under extreme parameters
8. CVaR Tail Risk Loss Accounting
"""

import math
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch

from gpu_options_pricer import GPUOptionsPricer, PricingEngineConfig, PricingResult


class TestAdversarialGPUOptionsPricer(unittest.TestCase):
    """Adversarial stress-testing suite executed directly on CUDA RTX 4080."""

    @classmethod
    def setUpClass(cls):
        cls.pricer = GPUOptionsPricer(device="cuda")
        print(f"\n[ADVERSARIAL SUITE SETUP] Initialized on {cls.pricer.device} ({cls.pricer.device_name})")
        if not cls.pricer.is_cuda:
            raise RuntimeError("Adversarial tests MUST run on CUDA hardware!")

    def setUp(self):
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 1. Extreme Volatility Stress Tests
    # -----------------------------------------------------------------------
    def test_extreme_volatility_near_zero(self):
        """Stress-test sigma = 0.0001 (near-zero volatility deterministic limit)."""
        S0, K, T, r = 100.0, 95.0, 0.5, 0.05
        sigma_near_zero = 0.0001

        res_call = self.pricer.price_black_scholes_analytical(S0, K, T, r, sigma_near_zero, "call")
        res_put = self.pricer.price_black_scholes_analytical(S0, K, T, r, sigma_near_zero, "put")

        expected_call = S0 - K * math.exp(-r * T)
        self.assertAlmostEqual(res_call.price, expected_call, places=2)
        self.assertAlmostEqual(res_put.price, 0.0, places=2)
        self.assertFalse(math.isnan(res_call.price))
        self.assertFalse(math.isinf(res_call.price))
        self.assertFalse(math.isnan(res_call.delta))
        self.assertFalse(math.isnan(res_call.gamma))

        res_mc_call = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma_near_zero,
            option_type="call", paths=1_000_000, model="gbm"
        )
        self.assertFalse(math.isnan(res_mc_call.price))
        self.assertFalse(math.isinf(res_mc_call.price))
        self.assertAlmostEqual(res_mc_call.price, expected_call, delta=0.05)

    def test_extreme_volatility_hyper_vol(self):
        """Stress-test sigma = 5.0 (500% annualized hyper-volatility)."""
        S0, K, T, r = 100.0, 100.0, 0.5, 0.05
        hyper_sigma = 5.0

        res_call = self.pricer.price_black_scholes_analytical(S0, K, T, r, hyper_sigma, "call")
        res_put = self.pricer.price_black_scholes_analytical(S0, K, T, r, hyper_sigma, "put")

        self.assertFalse(math.isnan(res_call.price))
        self.assertFalse(math.isinf(res_call.price))
        self.assertLessEqual(res_call.price, S0)
        self.assertLessEqual(res_put.price, K * math.exp(-r * T))

        res_mc = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=hyper_sigma,
            option_type="call", paths=1_000_000, model="gbm"
        )
        self.assertFalse(math.isnan(res_mc.price))
        self.assertFalse(math.isinf(res_mc.price))
        self.assertLessEqual(res_mc.price, S0)
        self.assertGreater(res_mc.price, 0.0)

    # -----------------------------------------------------------------------
    # 2. Extreme Time to Expiry Stress Tests
    # -----------------------------------------------------------------------
    def test_extreme_expiry_zero_dte_analytical_and_gbm(self):
        """Stress-test 0 DTE boundary collapse (T = 0.0)."""
        res_itm = self.pricer.price_black_scholes_analytical(110.0, 100.0, 0.0, 0.05, 0.20, "call")
        self.assertEqual(res_itm.price, 10.0)
        self.assertEqual(res_itm.delta, 1.0)
        self.assertEqual(res_itm.theta, 0.0)

        paths_0dte = self.pricer.monte_carlo_paths(S0=100.0, mu=0.05, sigma=0.20, T=0.0, steps=1, paths=10_000)
        self.assertTrue((paths_0dte == 100.0).all())

    def test_extreme_expiry_zero_dte_autograd_theta_singularity(self):
        """
        FAILING TEST / BUG PROBE:
        Autograd Greeks at T = 0.0 evaluates d/dT(sqrt(T)) = 1 / (2*sqrt(0)) -> inf.
        Verify whether Theta is finite or explodes to infinity.
        """
        greeks_0dte = self.pricer.autograd_greeks(
            S0=100.0, K=100.0, T=0.0, r=0.05, sigma=0.20, option_type="call", paths=10_000
        )
        print(f"\n[AUTOGRAD 0 DTE TELEMETRY] Greeks at T=0.0: {greeks_0dte}")
        self.assertFalse(
            math.isinf(greeks_0dte["theta"]),
            f"Singularity in Autograd Theta at T=0.0: theta={greeks_0dte['theta']} (must be finite float, not inf)"
        )

    def test_extreme_expiry_ultra_long(self):
        """Stress-test ultra-long maturity (T = 10.0 and T = 30.0 years)."""
        S0, K, r, sigma = 100.0, 100.0, 0.05, 0.25
        for T in [10.0, 30.0]:
            res_bs = self.pricer.price_black_scholes_analytical(S0, K, T, r, sigma, "call")
            self.assertFalse(math.isnan(res_bs.price))
            self.assertFalse(math.isinf(res_bs.price))
            self.assertGreater(res_bs.price, 0.0)
            self.assertLessEqual(res_bs.price, S0)

            res_mc = self.pricer.price_monte_carlo(
                spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
                option_type="call", paths=1_000_000, model="gbm"
            )
            self.assertFalse(math.isnan(res_mc.price))
            self.assertFalse(math.isinf(res_mc.price))
            self.assertAlmostEqual(res_mc.price, res_bs.price, delta=1.5)

    # -----------------------------------------------------------------------
    # 3. Extreme Strike Stress Tests
    # -----------------------------------------------------------------------
    def test_extreme_strikes_micro_and_mega(self):
        """Stress-test K = 0.01 (micro-strike) and K = 1,000,000.0 (mega-strike)."""
        S0, T, r, sigma = 100.0, 1.0, 0.05, 0.20

        res_call_micro = self.pricer.price_black_scholes_analytical(S0, 0.01, T, r, sigma, "call")
        res_put_micro = self.pricer.price_black_scholes_analytical(S0, 0.01, T, r, sigma, "put")
        self.assertAlmostEqual(res_call_micro.price, S0 - 0.01 * math.exp(-r * T), places=3)
        self.assertAlmostEqual(res_put_micro.price, 0.0, places=4)

        res_call_mega = self.pricer.price_black_scholes_analytical(S0, 1_000_000.0, T, r, sigma, "call")
        res_put_mega = self.pricer.price_black_scholes_analytical(S0, 1_000_000.0, T, r, sigma, "put")
        self.assertAlmostEqual(res_call_mega.price, 0.0, places=4)
        expected_put_mega = 1_000_000.0 * math.exp(-r * T) - S0
        self.assertAlmostEqual(res_put_mega.price, expected_put_mega, delta=1.0)

    # -----------------------------------------------------------------------
    # 4. Feller Condition Violations in Heston Stochastic Volatility
    # -----------------------------------------------------------------------
    def test_heston_feller_condition_severe_violations(self):
        """
        Stress-test severe Feller condition violations: 2*kappa*theta << xi^2.
        Verify Full Truncation Euler-Maruyama maintains non-negative variance and positive price paths.
        """
        S0, T, steps, paths = 100.0, 1.0, 50, 1_000_000
        # Violation Ratio: 1:20,000
        price_paths, var_paths = self.pricer.heston_stochastic_vol_paths(
            S0=S0, v0=0.02, kappa=0.1, theta=0.001, xi=2.0, rho=-0.5, T=T, steps=steps, paths=paths
        )
        self.assertEqual(torch.isnan(price_paths).sum().item(), 0)
        self.assertEqual(torch.isinf(price_paths).sum().item(), 0)
        self.assertEqual(torch.isnan(var_paths).sum().item(), 0)
        self.assertEqual(torch.isinf(var_paths).sum().item(), 0)
        self.assertTrue((var_paths >= 0.0).all().item(), "Negative variance detected under Feller violation!")
        self.assertTrue((price_paths > 0.0).all().item(), "Non-positive price detected under Feller violation!")

    # -----------------------------------------------------------------------
    # 5. Merton Extreme Jumps Stress Tests
    # -----------------------------------------------------------------------
    def test_merton_extreme_jumps_stability(self):
        """
        Stress-test Merton Jump-Diffusion with extreme jump dynamics:
        lambda = 50.0, mu_J = -0.5, sigma_J = 0.8.
        """
        S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        paths = 1_000_000

        paths_multi = self.pricer.merton_jump_diffusion_paths(
            S0=S0, mu=r, sigma=sigma, lambda_jump=50.0, mu_j=-0.5, sigma_j=0.8,
            T=T, steps=20, paths=paths
        )
        self.assertEqual(torch.isnan(paths_multi).sum().item(), 0)
        self.assertEqual(torch.isinf(paths_multi).sum().item(), 0)
        self.assertTrue((paths_multi > 0.0).all().item())

        res_merton = self.pricer.price_monte_carlo(
            spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
            option_type="call", paths=paths, model="merton", steps=20,
            lambda_jump=50.0, mu_j=-0.5, sigma_j=0.8
        )
        self.assertFalse(math.isnan(res_merton.price))
        self.assertFalse(math.isinf(res_merton.price))
        self.assertGreater(res_merton.price, 0.0)

    # -----------------------------------------------------------------------
    # 6. Concurrent Multi-Threaded GPU Pricing (8 Threads x 1M Paths)
    # -----------------------------------------------------------------------
    def test_concurrent_multithreaded_gpu_pricing(self):
        """
        Stress-test thread safety, memory reclamation, and CUDA stream concurrency:
        8 worker threads simultaneously submitting 1,000,000 path Monte Carlo jobs.
        """
        initial_alloc = torch.cuda.memory_allocated(self.pricer.device)
        num_threads = 8
        rounds = 3
        total_jobs = num_threads * rounds
        results, errors = [], []

        def worker_job(job_id: int):
            try:
                strike = 95.0 + (job_id % 10) * 1.0
                res = self.pricer.price_monte_carlo(
                    spot=100.0, strike=strike, dte_years=0.5, risk_free_rate=0.05, iv=0.25,
                    option_type="call" if (job_id % 2 == 0) else "put",
                    paths=1_000_000, model="gbm"
                )
                return job_id, res.price, res.execution_time_ms
            except Exception as e:
                return job_id, None, str(e)

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(worker_job, i) for i in range(total_jobs)]
            for fut in as_completed(futures):
                jid, price, status = fut.result()
                if price is not None:
                    results.append((jid, price, status))
                else:
                    errors.append((jid, status))

        total_elapsed = time.perf_counter() - t_start
        print(f"\n[CONCURRENT STRESS] Completed {len(results)}/{total_jobs} concurrent 1M-path jobs in {total_elapsed:.2f}s ({len(results)/total_elapsed:.1f} jobs/sec)")

        self.assertEqual(len(errors), 0, f"Concurrent execution errors encountered: {errors}")
        self.assertEqual(len(results), total_jobs)

        torch.cuda.empty_cache()
        final_alloc = torch.cuda.memory_allocated(self.pricer.device)
        vram_diff_mb = (final_alloc - initial_alloc) / (1024 * 1024)
        print(f"[VRAM RECLAMATION] Net allocated VRAM change: {vram_diff_mb:+.2f} MB")
        self.assertLess(vram_diff_mb, 50.0, "VRAM memory leak detected!")

    # -----------------------------------------------------------------------
    # 7. Longstaff-Schwartz LSM American Option Arbitrage Invariant
    # -----------------------------------------------------------------------
    def test_longstaff_schwartz_lsm_no_arbitrage_intrinsic_floor(self):
        """
        Adversarial test for Longstaff-Schwartz LSM American option no-arbitrage floor:
        An American option can NEVER be priced below its immediate exercise value:
        V_American(S0, 0) >= max(K - S0, 0) for Put, and max(S0 - K, 0) for Call.
        
        Evaluates 3 comprehensive validation layers:
        1. Boundary test cases: S0=10, K=50 ($40 floor), S0=5, K=50 ($45 floor), and S0=80, K=100 ($20 floor).
        2. Full 99-spot parameter sweep across S in [1..99], K=100.0 (T=0.5, r=0.05, sigma=0.25).
        3. Random Monte Carlo fuzzing over 50 randomized (S, K, T, r, sigma, opt_type) configurations.
        """
        # Part 1: Deep ITM Boundary Cases
        boundary_cases = [
            (10.0, 50.0, 0.5, 0.05, 0.20, "put", 40.00),
            (5.0, 50.0, 1.0, 0.08, 0.25, "put", 45.00),
            (80.0, 100.0, 0.5, 0.05, 0.25, "put", 20.00),
        ]
        for S0, K, T, r, sigma, opt_type, expected_floor in boundary_cases:
            res_boundary = self.pricer.price_american_lsm(
                spot=S0, strike=K, dte_years=T, risk_free_rate=r, iv=sigma,
                option_type=opt_type, steps=20, paths=20_000, seed=42
            )
            print(f"\n[LSM BOUNDARY CHECK] S0={S0}, K={K}: Price=${res_boundary.price:.5f} (Floor: ${expected_floor:.2f})")
            self.assertGreaterEqual(
                res_boundary.price, expected_floor,
                f"Arbitrage violation: American {opt_type} S0={S0}, K={K} price ${res_boundary.price:.5f} < floor ${expected_floor:.2f}"
            )
            self.assertGreaterEqual(res_boundary.early_exercise_premium, 0.0)

        # Part 2: Full 99-Spot Parameter Sweep S in [1..99], K=100.0
        K_sweep = 100.0
        T_sweep = 0.5
        r_sweep = 0.05
        sigma_sweep = 0.25
        sweep_violations = []

        for S in range(1, 100):
            spot = float(S)
            res = self.pricer.price_american_lsm(
                spot=spot, strike=K_sweep, dte_years=T_sweep, risk_free_rate=r_sweep, iv=sigma_sweep,
                option_type="put", steps=20, paths=20_000, seed=42
            )
            intrinsic = max(0.0, K_sweep - spot)
            if res.price < intrinsic:
                sweep_violations.append({
                    "spot": spot,
                    "strike": K_sweep,
                    "price": res.price,
                    "intrinsic": intrinsic,
                    "deficit": round(intrinsic - res.price, 6)
                })

        print(f"\n[LSM 99-SPOT SWEEP] Evaluated 99 spot prices: {len(sweep_violations)} violations")
        self.assertEqual(
            len(sweep_violations), 0,
            f"Arbitrage violations in 99-spot parameter sweep: {len(sweep_violations)} failed: {sweep_violations}"
        )

        # Part 3: Random Monte Carlo Fuzzing across 50 Configurations
        import random
        rng = random.Random(42)
        fuzz_violations = []

        for i in range(50):
            S_fuzz = round(rng.uniform(5.0, 250.0), 2)
            K_fuzz = round(rng.uniform(5.0, 250.0), 2)
            T_fuzz = round(rng.uniform(0.05, 2.0), 2)
            r_fuzz = round(rng.uniform(0.01, 0.08), 3)
            sigma_fuzz = round(rng.uniform(0.10, 0.60), 2)
            opt_type_fuzz = rng.choice(["put", "call"])

            res_fuzz = self.pricer.price_american_lsm(
                spot=S_fuzz, strike=K_fuzz, dte_years=T_fuzz, risk_free_rate=r_fuzz, iv=sigma_fuzz,
                option_type=opt_type_fuzz, steps=20, paths=20_000, seed=42 + i
            )
            intrinsic_fuzz = max(0.0, K_fuzz - S_fuzz) if opt_type_fuzz == "put" else max(0.0, S_fuzz - K_fuzz)
            rounded_intrinsic = round(intrinsic_fuzz, 5)

            if res_fuzz.price < rounded_intrinsic or not math.isfinite(res_fuzz.price) or res_fuzz.early_exercise_premium < 0.0:
                fuzz_violations.append({
                    "iteration": i,
                    "type": opt_type_fuzz,
                    "spot": S_fuzz,
                    "strike": K_fuzz,
                    "price": res_fuzz.price,
                    "intrinsic": rounded_intrinsic,
                    "early_prem": res_fuzz.early_exercise_premium
                })

        print(f"[LSM 50-CONFIG FUZZ] Evaluated 50 randomized configurations: {len(fuzz_violations)} violations")
        self.assertEqual(
            len(fuzz_violations), 0,
            f"Arbitrage violations in 50-config Monte Carlo fuzzing: {len(fuzz_violations)} failed: {fuzz_violations}"
        )

    # -----------------------------------------------------------------------
    # 8. Monte Carlo CVaR Tail Risk Loss Accounting
    # -----------------------------------------------------------------------
    def test_price_monte_carlo_cvar_tail_risk_non_zero(self):
        """
        FAILING TEST / BUG PROBE:
        In price_monte_carlo(), lines 1110-1114 define:
            losses = -payoffs * 100.0
            top_losses, _ = torch.topk(losses, k=k_tail)
            cvar_99 = max(0.0, top_losses.mean().item())
        Because payoffs >= 0, losses <= 0 always.
        Clamping max(0.0, top_losses) forces cvar_99 == 0.0 for EVERY call and put.
        Holding an option with premium paid has real downside tail risk (losing 100% of debit).
        Verify whether cvar_99 is non-zero for options with tail risk.
        """
        res = self.pricer.price_monte_carlo(
            spot=100.0, strike=100.0, dte_years=0.5, risk_free_rate=0.05, iv=0.20,
            option_type="call", paths=100_000
        )
        print(f"\n[CVAR TELEMETRY] MC Call price=${res.price:.4f}, cvar_99=${res.cvar_99}, var_99=${res.var_99}")
        self.assertGreater(
            res.cvar_99, 0.0,
            "Defect in CVaR computation: price_monte_carlo() yields cvar_99 == 0.0 identically because gross payoff was not netted with premium cost."
        )


if __name__ == "__main__":
    unittest.main()
