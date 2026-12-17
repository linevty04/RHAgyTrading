#!/usr/bin/env python3
"""
GPU Quantitative & Stochastic Engine for 2-Week Autonomous Trading Campaign.
Utilizes NVIDIA GeForce RTX 4080 with PyTorch CUDA acceleration for high-throughput
Merton Jump-Diffusion Monte Carlo simulations (1,000,000+ paths), extreme value analysis,
and dynamic exit threshold optimization.
"""

import os
import sys
import time
import math
import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger("gpu-quant-engine")

# Check GPU availability
try:
    import torch
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
    DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
    if HAS_CUDA:
        DEVICE_NAME = torch.cuda.get_device_name(0)
    else:
        DEVICE_NAME = "CPU"
except ImportError:
    HAS_TORCH = False
    HAS_CUDA = False
    DEVICE = None
    DEVICE_NAME = "None"

import numpy as np


class GPUQuantEngine:
    """
    High-performance GPU-accelerated Quantitative Trading Engine.
    Executes vectorized stochastic path simulations on NVIDIA RTX 4080.
    """

    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(device) if (device and HAS_TORCH) else DEVICE
        self.has_cuda = HAS_CUDA and (self.device.type == "cuda" if self.device else False)
        self.device_name = DEVICE_NAME

        logger.info(
            "Initialized GPUQuantEngine on %s (CUDA: %s)",
            self.device_name, self.has_cuda
        )

    def get_hardware_status(self) -> Dict[str, Any]:
        """Returns the hardware acceleration state and VRAM telemetry."""
        status = {
            "has_torch": HAS_TORCH,
            "has_cuda": self.has_cuda,
            "device": str(self.device),
            "device_name": self.device_name,
        }
        if self.has_cuda:
            vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            vram_allocated = torch.cuda.memory_allocated(0) / (1024**3)
            vram_reserved = torch.cuda.memory_reserved(0) / (1024**3)
            status.update({
                "vram_total_gb": round(vram_total, 2),
                "vram_allocated_gb": round(vram_allocated, 4),
                "vram_reserved_gb": round(vram_reserved, 4),
                "vram_free_gb": round(vram_total - vram_reserved, 2)
            })
        return status

    def simulate_merton_jump_diffusion(
        self,
        current_price: float,
        annual_volatility: float = 0.40,
        drift: float = 0.15,
        jump_intensity: float = 3.0,     # Expected jumps per year
        jump_mean: float = 0.04,         # Mean jump size (+4% shock)
        jump_std: float = 0.08,          # Volatility of jump shock
        days: int = 14,
        steps_per_day: int = 1,
        num_paths: int = 1_000_000
    ) -> Dict[str, Any]:
        """
        Runs 1,000,000-path Merton Jump-Diffusion simulation on GPU tensor cores.
        Simulates: dS_t = mu*S_t*dt + sigma*S_t*dW_t + J_t*S_t*dN_t
        """
        start_time = time.perf_counter()

        if not HAS_TORCH or not self.has_cuda:
            return self._simulate_cpu_numpy(
                current_price, annual_volatility, drift, jump_intensity, jump_mean, jump_std, days, num_paths
            )

        total_steps = days * steps_per_day
        dt = 1.0 / (252.0 * steps_per_day)  # Trading days convention

        # Compensator for martingale property: k = exp(mu_j + 0.5*sigma_j^2) - 1
        k = math.exp(jump_mean + 0.5 * (jump_std ** 2)) - 1.0
        drift_adjusted = drift - jump_intensity * k - 0.5 * (annual_volatility ** 2)

        with torch.no_grad():
            # Tensor allocated directly on GPU VRAM
            # Standard Brownian motion shocks: shape [total_steps, num_paths]
            dW = torch.randn((total_steps, num_paths), device=self.device, dtype=torch.float32)

            # Poisson jump arrivals
            poisson_lambda = jump_intensity * dt
            # Poisson arrivals approximation via Poisson or Bernouilli
            jumps_count = torch.poisson(torch.full((total_steps, num_paths), poisson_lambda, device=self.device))
            
            # Jump sizes: Normal(jump_mean, jump_std) * jumps_count
            jump_shocks = jumps_count * torch.normal(
                mean=jump_mean,
                std=jump_std,
                size=(total_steps, num_paths),
                device=self.device
            )

            # Log return increments: Delta ln(S) = (mu - lambda*k - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z + Jump
            drift_term = drift_adjusted * dt
            vol_term = annual_volatility * math.sqrt(dt) * dW
            d_log_s = drift_term + vol_term + jump_shocks

            # Cumulative sum across time steps
            cum_log_s = torch.cumsum(d_log_s, dim=0)

            # Add initial price log
            log_s0 = math.log(current_price)
            log_paths = log_s0 + cum_log_s

            # Exponentiate to get simulated price paths
            price_paths = torch.exp(log_paths)

            # Terminal prices at day 14 (last row)
            terminal_prices = price_paths[-1, :]

            # Maximum price achieved along each path over the 14-day window
            max_prices, _ = torch.max(price_paths, dim=0)
            min_prices, _ = torch.min(price_paths, dim=0)

            # Compute high-risk high-reward target probabilities
            prob_gain_5pct = (max_prices >= current_price * 1.05).float().mean().item()
            prob_gain_10pct = (max_prices >= current_price * 1.10).float().mean().item()
            prob_gain_15pct = (max_prices >= current_price * 1.15).float().mean().item()
            prob_gain_25pct = (max_prices >= current_price * 1.25).float().mean().item()
            prob_gain_40pct = (max_prices >= current_price * 1.40).float().mean().item()

            # Downside drawdown probabilities
            prob_loss_5pct = (min_prices <= current_price * 0.95).float().mean().item()
            prob_loss_10pct = (min_prices <= current_price * 0.90).float().mean().item()

            # Terminal statistics
            expected_price = terminal_prices.mean().item()
            median_price = terminal_prices.median().item()
            p10 = torch.quantile(terminal_prices, 0.10).item()
            p25 = torch.quantile(terminal_prices, 0.25).item()
            p75 = torch.quantile(terminal_prices, 0.75).item()
            p90 = torch.quantile(terminal_prices, 0.90).item()
            p95 = torch.quantile(terminal_prices, 0.95).item()

            # Value at Risk (VaR 99%) & Expected Shortfall (CVaR 99%)
            p01 = torch.quantile(terminal_prices, 0.01).item()
            var_99_dollar = max(0.0, current_price - p01)
            var_99_pct = (var_99_dollar / current_price) * 100.0

            tail_losses = terminal_prices[terminal_prices <= p01]
            cvar_99_dollar = max(0.0, current_price - tail_losses.mean().item()) if len(tail_losses) > 0 else var_99_dollar
            cvar_99_pct = (cvar_99_dollar / current_price) * 100.0

            # Dynamic optimal take-profit targets based on distribution
            dynamic_take_profit = p90
            dynamic_stop_loss = max(current_price * 0.92, p10)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "engine": "PyTorch-CUDA",
            "device": self.device_name,
            "num_paths": num_paths,
            "simulation_days": days,
            "compute_time_ms": round(elapsed_ms, 2),
            "current_price": round(current_price, 4),
            "expected_price": round(expected_price, 4),
            "median_price": round(median_price, 4),
            "expected_return_pct": round(((expected_price / current_price) - 1.0) * 100.0, 2),
            "quantiles": {
                "p10": round(p10, 4),
                "p25": round(p25, 4),
                "p75": round(p75, 4),
                "p90": round(p90, 4),
                "p95": round(p95, 4)
            },
            "upside_probabilities": {
                "prob_touch_5pct": round(prob_gain_5pct, 4),
                "prob_touch_10pct": round(prob_gain_10pct, 4),
                "prob_touch_15pct": round(prob_gain_15pct, 4),
                "prob_touch_25pct": round(prob_gain_25pct, 4),
                "prob_touch_40pct": round(prob_gain_40pct, 4)
            },
            "downside_risks": {
                "prob_drawdown_5pct": round(prob_loss_5pct, 4),
                "prob_drawdown_10pct": round(prob_loss_10pct, 4),
                "var_99_pct": round(var_99_pct, 2),
                "cvar_99_pct": round(cvar_99_pct, 2)
            },
            "recommended_triggers": {
                "take_profit_target": round(dynamic_take_profit, 2),
                "take_profit_upside_pct": round(((dynamic_take_profit / current_price) - 1.0) * 100.0, 2),
                "trailing_stop_loss": round(dynamic_stop_loss, 2),
                "stop_loss_pct": round(((dynamic_stop_loss / current_price) - 1.0) * 100.0, 2)
            }
        }

    def _simulate_cpu_numpy(
        self,
        current_price: float,
        annual_volatility: float,
        drift: float,
        jump_intensity: float,
        jump_mean: float,
        jump_std: float,
        days: int,
        num_paths: int = 100_000
    ) -> Dict[str, Any]:
        """Fallback CPU simulation using NumPy if CUDA is unavailable."""
        start_time = time.perf_counter()
        dt = 1.0 / 252.0
        total_steps = days
        k = math.exp(jump_mean + 0.5 * (jump_std ** 2)) - 1.0
        drift_adj = drift - jump_intensity * k - 0.5 * (annual_volatility ** 2)

        # Scale paths down for CPU
        actual_paths = min(num_paths, 200_000)
        dW = np.random.normal(0, np.sqrt(dt), (total_steps, actual_paths))
        poisson_lambda = jump_intensity * dt
        jumps = np.random.poisson(poisson_lambda, (total_steps, actual_paths))
        jump_sizes = jumps * np.random.normal(jump_mean, jump_std, (total_steps, actual_paths))

        d_log_s = drift_adj * dt + annual_volatility * dW + jump_sizes
        log_paths = np.log(current_price) + np.cumsum(d_log_s, axis=0)
        price_paths = np.exp(log_paths)

        terminal_prices = price_paths[-1, :]
        max_prices = np.max(price_paths, axis=0)
        min_prices = np.min(price_paths, axis=0)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        expected_price = float(np.mean(terminal_prices))
        p10 = float(np.percentile(terminal_prices, 10))
        p90 = float(np.percentile(terminal_prices, 90))

        return {
            "engine": "NumPy-CPU",
            "device": "CPU",
            "num_paths": actual_paths,
            "simulation_days": days,
            "compute_time_ms": round(elapsed_ms, 2),
            "current_price": round(current_price, 4),
            "expected_price": round(expected_price, 4),
            "expected_return_pct": round(((expected_price / current_price) - 1.0) * 100.0, 2),
            "quantiles": {"p10": round(p10, 4), "p90": round(p90, 4)},
            "upside_probabilities": {
                "prob_touch_10pct": round(float(np.mean(max_prices >= current_price * 1.10)), 4),
                "prob_touch_20pct": round(float(np.mean(max_prices >= current_price * 1.20)), 4)
            },
            "recommended_triggers": {
                "take_profit_target": round(p90, 2),
                "trailing_stop_loss": round(max(current_price * 0.92, p10), 2)
            }
        }

    def analyze_order_book_microstructure(self, book_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyzes Level 2 order book snapshots to detect bid/ask wall imbalance,
        institutional depth, and immediate price momentum pressure.
        """
        books = book_data.get("books", [])
        if not books:
            return {"status": "no_book_data"}

        results = {}
        for book in books:
            sym = book.get("symbol")
            asks = book.get("asks", [])
            bids = book.get("bids", [])

            total_bid_vol = sum(float(b.get("quantity", 0)) for b in bids)
            total_ask_vol = sum(float(a.get("quantity", 0)) for a in asks)
            total_vol = total_bid_vol + total_ask_vol

            if total_vol > 0:
                imbalance = (total_bid_vol - total_ask_vol) / total_vol
            else:
                imbalance = 0.0

            # Detect walls (levels with > 3x average level size)
            bid_wall = None
            if bids:
                avg_bid = total_bid_vol / len(bids)
                heavy_bids = [b for b in bids if float(b.get("quantity", 0)) > 2.5 * avg_bid]
                if heavy_bids:
                    bid_wall = heavy_bids[0]

            ask_wall = None
            if asks:
                avg_ask = total_ask_vol / len(asks)
                heavy_asks = [a for a in asks if float(a.get("quantity", 0)) > 2.5 * avg_ask]
                if heavy_asks:
                    ask_wall = heavy_asks[0]

            results[sym] = {
                "total_bid_depth": round(total_bid_vol, 0),
                "total_ask_depth": round(total_ask_vol, 0),
                "order_book_imbalance": round(imbalance, 3), # -1 (heavy sell pressure) to +1 (heavy buy pressure)
                "sentiment": "bullish" if imbalance > 0.15 else ("bearish" if imbalance < -0.15 else "neutral"),
                "bid_wall": bid_wall,
                "ask_wall": ask_wall
            }

        return results


if __name__ == "__main__":
    engine = GPUQuantEngine()
    print("Hardware status:", engine.get_hardware_status())
    print("\nRunning benchmark: 1,000,000-path Merton Jump Diffusion on NVO ($37.98)...")
    res = engine.simulate_merton_jump_diffusion(
        current_price=37.98,
        annual_volatility=0.38,
        drift=0.25,
        jump_intensity=4.0,
        jump_mean=0.06,
        jump_std=0.08,
        days=14,
        num_paths=1_000_000
    )
    print(f"Engine: {res['engine']} | Time: {res['compute_time_ms']} ms")
    print(f"Current Price: ${res['current_price']} -> Expected 14D: ${res['expected_price']} (+{res['expected_return_pct']}%)")
    print("Upside Probabilities:", res["upside_probabilities"])
    print("Recommended Triggers:", res["recommended_triggers"])
