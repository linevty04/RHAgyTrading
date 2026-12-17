#!/usr/bin/env python3
"""
CUDA GPU verification for 3D Batched Owen-Scrambled Sobol QMC Options Kernel,
Arbitrage-Free 2D Implied Volatility Smile Manifold, and QTPO RMT + Entropic Mirror Descent.
"""
from __future__ import annotations

import math
import os
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
PROJECT_ROOT = os.path.dirname(CAMPAIGN_ROOT)
for _p in (CAMPAIGN_ROOT, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_options_pricer import GPUOptionsPricer, PricingEngineConfig
from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer


class TestBatchedSobolAndSmileManifold(unittest.TestCase):
    def test_iv_smile_manifold_butterfly_convexity_and_underpriced_outlier(self):
        pricer = GPUOptionsPricer(config=PricingEngineConfig(paths=16384, steps=12, seed=7))
        cands = [
            {"contract_id": "k90", "symbol": "AMD", "expiration_date": "2026-12-18", "spot": 100.0, "strike": 90.0, "dte": 30, "implied_volatility": 0.40},
            {"contract_id": "k95", "symbol": "AMD", "expiration_date": "2026-12-18", "spot": 100.0, "strike": 95.0, "dte": 30, "implied_volatility": 0.37},
            {"contract_id": "k100", "symbol": "AMD", "expiration_date": "2026-12-18", "spot": 100.0, "strike": 100.0, "dte": 30, "implied_volatility": 0.35},
            {"contract_id": "k105", "symbol": "AMD", "expiration_date": "2026-12-18", "spot": 100.0, "strike": 105.0, "dte": 30, "implied_volatility": 0.27},
            {"contract_id": "k110", "symbol": "AMD", "expiration_date": "2026-12-18", "spot": 100.0, "strike": 110.0, "dte": 30, "implied_volatility": 0.36},
            {"contract_id": "k115", "symbol": "AMD", "expiration_date": "2026-12-18", "spot": 100.0, "strike": 115.0, "dte": 30, "implied_volatility": 0.38},
        ]
        out = pricer.fit_iv_smile_manifold(cands, risk_free_rate=0.045)
        self.assertEqual(len(out), 6)
        self.assertGreaterEqual(out["k105"]["smile_convexity"], 0.0)
        self.assertLess(out["k105"]["iv_surface_residual"], -0.04)
        self.assertGreater(out["k105"]["fitted_iv"], 0.31)

    def test_batched_3d_sobol_qmc_speed_and_accuracy(self):
        pricer = GPUOptionsPricer(config=PricingEngineConfig(paths=32768, steps=16, seed=99))
        specs = []
        for i in range(40):
            is_call = (i % 2 == 0)
            strike = 95.0 + (i % 11) * 1.0
            specs.append(
                {
                    "contract_id": f"c-{i}",
                    "S0": 100.0,
                    "K": strike,
                    "T": (10 + (i % 25)) / 365.0,
                    "r": 0.045,
                    "sigma": 0.25 + 0.01 * (i % 8),
                    "option_type": "call" if is_call else "put",
                    "ask_price": 2.80,
                    "bid_price": 2.70,
                    "sentiment_score": 0.50 if is_call else -0.50,
                    "order_flow_imbalance": 0.25 if is_call else -0.25,
                }
            )
        _ = pricer.price_contracts_batched(specs[:4], paths=8192, steps=8)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = pricer.price_contracts_batched(specs, paths=32768, steps=16)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        self.assertEqual(len(res), 40)
        self.assertLess(elapsed, 3.5)
        for r in res:
            self.assertGreaterEqual(r["mc_price"], 0.0)
            self.assertGreaterEqual(r["lsm_price"], 0.0)
            self.assertTrue(0.0 <= r["mc_pop"] <= 1.0)
            self.assertTrue(0.0 <= r["first_passage_tp_pop"] <= 1.0)
            self.assertGreaterEqual(r["cvar_99"], 0.0)
            self.assertTrue(math.isfinite(r["vanna"]) and math.isfinite(r["vomma"]))

    def test_gpu_qtpo_frontier_with_rmt_and_entropic_mirror_descent(self):
        rng = np.random.default_rng(2026)
        syms = [f"ASSET{i}" for i in range(18)]
        rets = rng.normal(0.0004, 0.018, size=(252, 18))
        rets[:, 0] += 0.0018
        rets[:, 1] += 0.0015
        exp_rets = np.full(18, 0.08, dtype=np.float64)
        exp_rets[0] = 0.48
        exp_rets[1] = 0.42
        cur_w = np.ones(18, dtype=np.float64) / 18.0
        opt = QuantumPortfolioOptimizer()
        with patch.object(opt, "_record_optimization_to_db", return_value=None):
            front = opt.optimize_portfolio_frontier(
                symbols=syms,
                returns_history=rets,
                expected_returns=exp_rets,
                current_weights=cur_w,
                num_simulations=200_000,
            )
        self.assertEqual(front["status"], "success")
        self.assertGreater(front["max_sharpe_ratio"], 1.5)
        by_sym = {row["symbol"]: row for row in front["allocations"]}
        self.assertGreater(
            by_sym["ASSET0"]["optimal_sharpe_pct"] + by_sym["ASSET1"]["optimal_sharpe_pct"],
            55.0,
        )


if __name__ == "__main__":
    unittest.main()
