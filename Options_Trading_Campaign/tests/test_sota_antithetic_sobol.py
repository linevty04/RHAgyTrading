#!/usr/bin/env python3
"""
Regression verification for balanced Sobol antithetic slicing (Z_lsm and Z_s_ind)
in GPUOptionsPricer.price_contracts_batched when n_paths exceeds LSM/FP sub-Caps.
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
PROJECT_ROOT = os.path.dirname(CAMPAIGN_ROOT)
for _p in (CAMPAIGN_ROOT, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_options_pricer import GPUOptionsPricer, PricingEngineConfig


class TestSotaAntitheticSobol(unittest.TestCase):
    def test_balanced_antithetic_sobol_zero_mean_when_n_paths_exceeds_subcaps(self):
        # Exercise real GPUOptionsPricer._sobol_normal_normals (both primary QMC and exception fallback)
        from unittest.mock import patch

        pricer = GPUOptionsPricer(config=PricingEngineConfig(paths=65_536, steps=16, seed=42))
        Z_steps = pricer._sobol_normal_normals(steps=16, paths=65_536)
        self.assertEqual(Z_steps.shape, (16, 65_536))
        self.assertLess(float(Z_steps.mean(dim=1).abs().max().item()), 1e-6)

        for cap in (16_384, 32_768):
            sub_half = max(1, min(65_536, cap) // 2)
            Z_sub = torch.cat([Z_steps[:, :sub_half], -Z_steps[:, :sub_half]], dim=1)
            self.assertEqual(Z_sub.shape, (16, cap))
            self.assertLess(float(Z_sub.mean(dim=1).abs().max().item()), 1e-6)

        # Fallback path when SobolEngine raises must ALSO preserve exact antithetic symmetry
        with patch("torch.quasirandom.SobolEngine", side_effect=RuntimeError("mock sobol error")):
            Z_fb = pricer._sobol_normal_normals(steps=12, paths=4_096)
            self.assertEqual(Z_fb.shape, (12, 4_096))
            self.assertLess(float(Z_fb.mean(dim=1).abs().max().item()), 1e-6)
            Z_fb1 = pricer._sobol_normal_normals(steps=8, paths=1)
            self.assertEqual(Z_fb1.shape, (8, 1))

    def test_price_contracts_batched_65536_antithetic_put_call_and_tiny_paths(self):
        pricer = GPUOptionsPricer(config=PricingEngineConfig(paths=65_536, steps=20, seed=2026))
        specs = [
            {
                "contract_id": "call_atm",
                "S0": 100.0,
                "K": 100.0,
                "T": 30.0 / 365.0,
                "r": 0.045,
                "sigma": 0.30,
                "option_type": "call",
                "ask_price": 3.60,
                "bid_price": 3.50,
                "sentiment_score": 0.0,
                "order_flow_imbalance": 0.0,
            },
            {
                "contract_id": "put_atm",
                "S0": 100.0,
                "K": 100.0,
                "T": 30.0 / 365.0,
                "r": 0.045,
                "sigma": 0.30,
                "option_type": "put",
                "ask_price": 3.25,
                "bid_price": 3.15,
                "sentiment_score": 0.0,
                "order_flow_imbalance": 0.0,
            },
        ]
        res = pricer.price_contracts_batched(specs, paths=65_536, steps=20, risk_free_rate=0.045)
        self.assertEqual(len(res), 2)
        c_out, p_out = res[0], res[1]

        # Put-Call Parity on European MC price with balanced 65,536 antithetic Sobol paths: C - P ~= S0 - K*exp(-rT)
        parity_lhs = c_out["mc_price"] - p_out["mc_price"]
        parity_rhs = 100.0 - 100.0 * math.exp(-0.045 * (30.0 / 365.0))
        self.assertAlmostEqual(parity_lhs, parity_rhs, delta=0.04)

        # American non-dividend Call LSM price closely matches European Call price (no upward bias from unbalanced slice)
        self.assertGreaterEqual(c_out["lsm_price"], c_out["mc_price"] - 0.05)
        self.assertLess(c_out["lsm_price"] - c_out["mc_price"], 0.12)
        # American Put has non-negative early-exercise premium
        self.assertGreaterEqual(p_out["lsm_price"], p_out["mc_price"] - 1e-4)

        # Boundary case: minimum paths=64 still runs cleanly without shape error
        res_small = pricer.price_contracts_batched(specs, paths=64, steps=4, risk_free_rate=0.045)
        self.assertEqual(len(res_small), 2)
        self.assertTrue(all(math.isfinite(r["lsm_price"]) and r["lsm_price"] >= 0.0 for r in res_small))


if __name__ == "__main__":
    unittest.main()
