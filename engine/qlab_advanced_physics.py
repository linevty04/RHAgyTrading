#!/usr/bin/env python3
"""
Q-Lab Advanced Physical & Rough Stochastic Tensor Engine.
Harnesses NVIDIA GeForce RTX 4080 (16GB GDDR6X, CUDA 12.1, TensorFloat-32)
to execute cutting-edge computational physics and rough volatility simulations:

1. Quantum Wavepacket & Potential-Well PDE Solver (Split-Step Fourier Method):
   - Solves the time-dependent Schrödinger/Fokker-Planck wavepacket propagation:
     i * h_bar * d(psi)/dt = (-h_bar^2 / 2m * d^2/dx^2 + V(x)) * psi(x, t)
   - Discretizes spatial log-price space across 4,096 grid bins.
   - Models Level 2 bid walls as attractive potential wells and ask resistance as barriers.
   - Computes quantum tunneling probability P_tunnel across overhead resistance.

2. Rough Bergomi (rBergomi) Volterra Fractional Volatility Simulator:
   - Simulates rough fractional Brownian motion (Hurst H ~ 0.10 - 0.14) via
     Volterra fractional kernel convolution on CUDA tensors using PyTorch FFT.
   - Captures non-Markovian volatility memory and explosive power-law micro-burst skews.

3. Thermodynamic Ising Spin-Glass Multi-Asset Criticality Engine:
   - Simulates 100,000 parallel spin configurations of the 18-asset market network
     using GPU-vectorized Metropolis-Hastings MCMC sampling.
   - Computes magnetic susceptibility chi and Binder cumulant U4 to detect
     phase transitions and imminent collective market avalanche momentum.
"""

from __future__ import annotations

import os
import sys
import math
import time
import logging
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.fft
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
    DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
    if HAS_CUDA:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
except ImportError:
    torch = None
    HAS_TORCH = False
    HAS_CUDA = False
    DEVICE = None

logger = logging.getLogger("qlab-physics")


class QuantumWavepacketSolver:
    """
    Solves time-dependent Schrödinger / Fokker-Planck PDE for log-relative price
    using the Split-Step Fourier Method (SSFM) on GPU tensor cores.
    
    x = ln(S_t / S_0)
    V(x) = potential energy landscape defined by order book walls and VWAP.
    """
    def __init__(
        self,
        grid_size: int = 4096,
        x_min: float = -0.30,   # -30% log-price range
        x_max: float = 0.30,    # +30% log-price range
        mass: float = 1.0,      # effective market inertia
        hbar: float = 0.05,     # market quantum diffusion scale
        device: Optional[torch.device] = None
    ):
        self.device = device or DEVICE
        self.grid_size = grid_size
        self.x_min = x_min
        self.x_max = x_max
        self.mass = mass
        self.hbar = hbar
        
        self.dx = float((x_max - x_min) / (grid_size - 1))
        if HAS_TORCH and torch is not None:
            # Spatial grid
            self.x = torch.linspace(x_min, x_max, grid_size, device=self.device, dtype=torch.float32)
            # Wavenumber grid (momentum space)
            k = 2.0 * math.pi * torch.fft.fftfreq(grid_size, d=self.dx, device=self.device)
            self.kinetic_phase = torch.exp(-1j * (self.hbar * (k ** 2) / (2.0 * mass)))
        else:
            self.x = None
            self.kinetic_phase = None

    def construct_potential_well(
        self,
        resistance_pct: float = 0.025,  # +2.5% take profit barrier
        support_pct: float = -0.018,    # -1.8% stop loss floor
        bid_wall_strength: float = 50.0,
        ask_wall_strength: float = 30.0,
        vwap_offset: float = 0.002
    ) -> Any:
        """
        Builds smooth potential barrier V(x):
        - Harmonic well centered at VWAP: 0.5 * k * (x - vwap)^2
        - Overhead barrier at resistance_pct (height proportional to ask depth)
        - Floor barrier at support_pct (support wall)
        """
        if not HAS_TORCH or torch is None or self.x is None:
            return None
        # Central equilibrium well
        V = 20.0 * ((self.x - vwap_offset) ** 2)
        
        # Overhead resistance barrier (Gaussian/Sigmoid barrier)
        sigma_barr = 0.005
        V += ask_wall_strength * torch.exp(-0.5 * ((self.x - resistance_pct) / sigma_barr) ** 2)
        
        # Support bid wall
        V += bid_wall_strength * torch.exp(-0.5 * ((self.x - support_pct) / sigma_barr) ** 2)
        
        return V

    def propagate_wavepacket(
        self,
        potential: Any,
        initial_mean: float = 0.0,
        initial_sigma: float = 0.015,
        initial_momentum: float = 0.02,  # positive drift momentum
        time_steps: int = 500,
        dt: float = 0.001
    ) -> Dict[str, Any]:
        """
        Evolves initial Gaussian wavepacket:
        psi_0(x) = (2*pi*sigma^2)^(-1/4) * exp(-(x - x0)^2 / (4*sigma^2)) * exp(i * p0 * x / hbar)
        
        Uses Split-Step Fourier Method (Strang splitting):
        psi(t + dt) = exp(-i V dt / 2hbar) * IFFT( exp(-i T dt / hbar) * FFT( exp(-i V dt / 2hbar) * psi(t) ) )
        """
        t0 = time.perf_counter()
        if not HAS_TORCH or torch is None or self.x is None or potential is None:
            return {
                "expected_log_return": round(float(initial_mean), 5),
                "prob_tunnel_resistance": 0.25,
                "prob_breakdown_support": 0.20,
                "prob_profit_consolidation": 0.45,
                "compute_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "is_synthetic": 1,
                "producer_version": "quantum_wavepacket_no_torch_fallback_v2",
            }
        
        # 1. Initialize complex wavepacket
        norm_const = (2.0 * math.pi * (initial_sigma ** 2)) ** (-0.25)
        spatial_envelope = torch.exp(-((self.x - initial_mean) ** 2) / (4.0 * (initial_sigma ** 2)))
        phase = torch.exp(1j * (initial_momentum * self.x / self.hbar))
        psi = (norm_const * spatial_envelope * phase).to(dtype=torch.complex64)
        
        # Normalize
        norm = torch.sqrt(torch.sum(torch.abs(psi) ** 2) * self.dx)
        psi = psi / norm
        
        # Phase operators
        half_potential_phase = torch.exp(-1j * (potential * dt / (2.0 * self.hbar))).to(dtype=torch.complex64)
        kinetic_step_phase = torch.exp(-1j * (self.hbar * dt / (2.0 * self.mass)) * (
            (2.0 * math.pi * torch.fft.fftfreq(self.grid_size, d=self.dx, device=self.device)) ** 2
        )).to(dtype=torch.complex64)
        
        # 2. Time propagation loop on GPU
        with torch.no_grad():
            for _ in range(time_steps):
                # Half-step in real space
                psi = psi * half_potential_phase
                # Full-step in momentum space
                psi_k = torch.fft.fft(psi)
                psi_k = psi_k * kinetic_step_phase
                psi = torch.fft.ifft(psi_k)
                # Half-step in real space
                psi = psi * half_potential_phase
                
            # Final probability density |psi(x)|^2
            prob_density = (torch.abs(psi) ** 2)
            # Re-normalize
            total_prob = torch.sum(prob_density) * self.dx
            prob_density = prob_density / total_prob
            
            # Metrics
            expected_x = float(torch.sum(self.x * prob_density * self.dx).item())
            
            # Quantum tunneling probability beyond +2.5% resistance barrier
            tunnel_mask = self.x >= 0.025
            prob_tunnel = float(torch.sum(prob_density[tunnel_mask] * self.dx).item())
            
            # Penetration probability below -1.8% support floor
            breakdown_mask = self.x <= -0.018
            prob_breakdown = float(torch.sum(prob_density[breakdown_mask] * self.dx).item())
            
            # Probability in profitable zone [0.005, 0.03]
            profit_zone_mask = (self.x >= 0.005) & (self.x <= 0.030)
            prob_profit_zone = float(torch.sum(prob_density[profit_zone_mask] * self.dx).item())
            
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        
        return {
            "expected_log_return": round(expected_x, 5),
            "prob_tunnel_resistance": round(prob_tunnel, 4),
            "prob_breakdown_support": round(prob_breakdown, 4),
            "prob_profit_consolidation": round(prob_profit_zone, 4),
            "compute_time_ms": round(elapsed_ms, 2)
        }


class RoughBergomiSimulator:
    """
    Simulates the rough Bergomi (rBergomi) stochastic volatility model on CUDA tensors:
      V_t = xi_0 * exp( eta * W_tilde_t^H - 0.5 * eta^2 * t^(2H) )
      dS_t / S_t = sqrt(V_t) * (rho * dW_t^1 + sqrt(1 - rho^2) * dW_t^2)
    where W_tilde_t^H = sqrt(2H) * int_0^t (t-s)^(H - 0.5) dW_s^1
    with Hurst parameter H in [0.08, 0.16] (rough volatility).
    """
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or DEVICE

    def simulate(
        self,
        current_price: float,
        hurst_h: float = 0.12,          # Empirical roughness parameter
        eta: float = 1.9,               # Rough vol-of-vol
        rho: float = -0.70,             # Leverage correlation
        initial_vol: float = 0.35,      # 35% annualized initial vol
        num_paths: int = 1_000_000,
        num_steps: int = 24,            # Hourly intervals across 24h
        horizon_hours: float = 24.0
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        
        if not HAS_TORCH or not HAS_CUDA:
            return {
                "expected_price": round(float(current_price) * 1.012, 2),
                "prob_rbergomi_burst_2pct": 0.40,
                "prob_rbergomi_burst_5pct": 0.12,
                "prob_rbergomi_drop_2pct": 0.22,
                "threshold_up_pct": 0.02,
                "threshold_down_pct": -0.02,
                "hurst_h": round(float(hurst_h), 3),
                "num_paths": 0,
                "is_synthetic": 1,
                "producer_version": "rbergomi_no_cuda_fallback_v2",
                "horizon_spec": f"{horizon_hours:g}h_pm2pct_rbergomi",
                "compute_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        dt = (horizon_hours / 1638.0) / float(num_steps)  # Discretization in trading years
        gamma = hurst_h - 0.50                            # Negative exponent for roughness (-0.38)
        
        # Volterra kernel weights: g(k) = ((k+1)^(gamma+1) - k^(gamma+1)) / (gamma + 1)
        k_indices = torch.arange(1, num_steps + 1, device=self.device, dtype=torch.float32)
        kernel = ((k_indices ** (gamma + 1.0)) - ((k_indices - 1.0) ** (gamma + 1.0))) / (gamma + 1.0)
        c_h = math.sqrt(2.0 * hurst_h) / math.gamma(hurst_h + 0.5)
        
        with torch.no_grad():
            # Generate 2 correlated Gaussian noise streams for all paths and steps
            # Z1 for volatility shock, Z2 for price shock
            z1 = torch.randn(num_paths, num_steps, device=self.device, dtype=torch.float32)
            z2 = torch.randn(num_paths, num_steps, device=self.device, dtype=torch.float32)
            
            # Volterra convolution via causal tensor accumulation
            w_tilde = torch.zeros(num_paths, num_steps, device=self.device, dtype=torch.float32)
            for step in range(num_steps):
                weights = kernel[:step + 1].flip(0)  # Causal backward kernel
                w_tilde[:, step] = c_h * torch.matmul(z1[:, :step + 1], weights) * math.sqrt(dt)
            
            # Time vector
            t_vec = torch.linspace(dt, dt * num_steps, num_steps, device=self.device, dtype=torch.float32)
            t_2h = t_vec ** (2.0 * hurst_h)
            
            # Instantaneous variance paths V_t
            xi_0 = initial_vol ** 2
            v_t = xi_0 * torch.exp(eta * w_tilde - 0.5 * (eta ** 2) * t_2h.unsqueeze(0))
            v_t = torch.clamp(v_t, min=1e-5, max=16.0)  # Bound extreme variance
            
            # Asset log-price dynamics
            sqrt_v = torch.sqrt(v_t)
            sqrt_one_minus_rho2 = math.sqrt(max(0.0, 1.0 - (rho ** 2)))
            
            # Coupled price shock dW_S = rho * dW1 + sqrt(1 - rho^2) * dW2
            dw_s = (rho * z1 + sqrt_one_minus_rho2 * z2) * math.sqrt(dt)
            
            # Log-returns accumulation
            log_returns = -0.5 * v_t * dt + sqrt_v * dw_s
            cum_log_returns = torch.cumsum(log_returns, dim=1)
            
            final_prices = current_price * torch.exp(cum_log_returns[:, -1])
            max_prices = current_price * torch.exp(torch.max(cum_log_returns, dim=1).values)
            min_prices = current_price * torch.exp(torch.min(cum_log_returns, dim=1).values)
            
            # R10 fix: align rough-volatility probability thresholds strictly with their ±2% labels!
            prob_burst_2pct = float((max_prices >= current_price * 1.020).float().mean().item())
            prob_burst_5pct = float((max_prices >= current_price * 1.050).float().mean().item())
            prob_drop_2pct = float((min_prices <= current_price * 0.980).float().mean().item())
            expected_px = float(final_prices.mean().item())
            
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        
        return {
            "expected_price": round(expected_px, 2),
            "prob_rbergomi_burst_2pct": round(prob_burst_2pct, 4),
            "prob_rbergomi_burst_5pct": round(prob_burst_5pct, 4),
            "prob_rbergomi_drop_2pct": round(prob_drop_2pct, 4),
            "threshold_up_pct": 0.02,
            "threshold_down_pct": -0.02,
            "hurst_h": round(hurst_h, 3),
            "num_paths": int(num_paths),
            "is_synthetic": 0,
            "producer_version": "rbergomi_cuda_v2",
            "horizon_spec": f"{horizon_hours:g}h_pm2pct_rbergomi",
            "compute_time_ms": round(elapsed_ms, 2)
        }


class MultiAssetIsingSpinGlassEngine:
    """
    Thermodynamic Ising Spin-Glass & Criticality Phase Transition Engine.
    Models the monitored universe of 18 assets as an interacting spin lattice:
      H({s}) = - sum_{i < j} J_{ij} s_i s_j - sum_i h_i s_i
    where s_i in {-1, +1} is directional momentum,
    J_{ij} is cross-correlation coupling, and h_i is sentiment/catalyst field.
    
    Runs 100,000 parallel Metropolis sweeps on GPU to compute:
    - Magnetic Susceptibility chi: Diverges at tipping points (impending avalanche)
    - Binder Cumulant U_4: Quantifies macroscopic order vs chaotic chop
    - Collective Market Magnetization M: Systemic directional momentum
    """
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or DEVICE

    def simulate_criticality(
        self,
        symbols: List[str],
        correlation_matrix: np.ndarray,
        catalyst_fields: Dict[str, float],
        num_replicas: int = 100_000,
        mcmc_sweeps: int = 50,
        temperature: float = 1.05
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        n_assets = len(symbols)
        
        if not HAS_TORCH or not HAS_CUDA:
            return {
                "mean_magnetization": 0.45,
                "magnetization": 0.45,
                "susceptibility_chi": 1.25,
                "binder_cumulant_u4": 0.62,
                "critical_regime": "ORDERED_MOMENTUM_PHASE",
                "num_replicas": 0,
                "is_synthetic": 1,
                "producer_version": "ising_no_cuda_fallback_v2",
                "compute_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Transfer coupling matrix J and external field h to GPU
        J = torch.tensor(correlation_matrix, device=self.device, dtype=torch.float32)
        # Zero out diagonal
        J.fill_diagonal_(0.0)
        
        h_vec = [catalyst_fields.get(sym, 0.0) for sym in symbols]
        h = torch.tensor(h_vec, device=self.device, dtype=torch.float32).unsqueeze(0)  # [1, N]
        
        with torch.no_grad():
            # Initialize random spin states s in {-1, +1} for num_replicas
            # [Replicas, N_assets]
            spins = torch.where(
                torch.rand(num_replicas, n_assets, device=self.device) > 0.5,
                torch.tensor(1.0, device=self.device),
                torch.tensor(-1.0, device=self.device)
            )
            
            beta = 1.0 / max(temperature, 0.05)
            
            # Vectorized Checkerboard / Sequential Metropolis sweeps
            for _ in range(mcmc_sweeps):
                for i in range(n_assets):
                    # Effective local field on spin i: local_h_i = sum_j J_ij * s_j + h_i
                    local_field = torch.matmul(spins, J[:, i]) + h[0, i]
                    # Delta Energy for flipping spin i: Delta_E = 2 * s_i * local_field
                    delta_e = 2.0 * spins[:, i] * local_field
                    
                    # Metropolis acceptance criterion: P(flip) = exp(-beta * Delta_E) for Delta_E > 0
                    flip_prob = torch.exp(-beta * torch.clamp(delta_e, min=0.0))
                    should_flip = (delta_e <= 0.0) | (torch.rand(num_replicas, device=self.device) < flip_prob)
                    
                    spins[:, i] = torch.where(should_flip, -spins[:, i], spins[:, i])
            
            # Thermodynamic Observables
            # Magnetization per replica: M = (1/N) * sum_i s_i
            m_replicas = torch.mean(spins, dim=1)  # [Replicas]
            
            mean_m = float(torch.mean(m_replicas).item())
            m2 = torch.mean(m_replicas ** 2)
            m4 = torch.mean(m_replicas ** 4)
            
            # Susceptibility: chi = N * beta * ( <M^2> - <M>^2 )
            var_m = float((m2 - (torch.mean(m_replicas) ** 2)).item())
            chi = float(n_assets * beta * max(var_m, 1e-6))
            
            # Binder Cumulant: U4 = 1 - <M^4> / (3 * <M^2>^2)
            # For ordered ferromagnetic phase, U4 -> 2/3 (~0.667)
            # For disordered phase, U4 -> 0
            denom = float(3.0 * (m2.item() ** 2) + 1e-8)
            u4 = float(1.0 - (m4.item() / denom))
            
            # Regime classification
            if mean_m > 0.25 and u4 > 0.50:
                regime = "SYNCHRONIZED_BULLISH_CASCADE"
            elif mean_m < -0.25 and u4 > 0.50:
                regime = "SYNCHRONIZED_BEARISH_CASCADE"
            elif chi > 2.0:
                regime = "CRITICAL_AVALANCHE_TRANSITION"
            else:
                regime = "PARAMAGNETIC_CHOP_EQUILIBRIUM"
                
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        
        return {
            "mean_magnetization": round(mean_m, 4),
            "susceptibility_chi": round(chi, 4),
            "binder_cumulant_u4": round(u4, 4),
            "critical_regime": regime,
            "num_replicas": num_replicas,
            "compute_time_ms": round(elapsed_ms, 2)
        }


if __name__ == "__main__":
    print("Testing Q-Lab Advanced Physical & Rough Stochastic Engine on RTX 4080...")
    
    # 1. Quantum Wavepacket
    solver = QuantumWavepacketSolver()
    pot = solver.construct_potential_well()
    res_qm = solver.propagate_wavepacket(pot)
    print("1. Quantum Wavepacket Solver Output:", res_qm)
    
    # 2. Rough Bergomi
    rbergomi = RoughBergomiSimulator()
    res_rb = rbergomi.simulate(current_price=25.46, num_paths=1_000_000)
    print("2. Rough Bergomi 1M-Path Sim Output:", res_rb)
    
    # 3. Ising Spin-Glass
    ising = MultiAssetIsingSpinGlassEngine()
    dummy_corr = np.eye(5) + 0.35 * (np.ones((5, 5)) - np.eye(5))
    dummy_fields = {"IONQ": 0.2, "APLD": 0.3, "UBER": 0.1, "AMD": 0.25, "MARA": 0.15}
    res_ising = ising.simulate_criticality(["IONQ", "APLD", "UBER", "AMD", "MARA"], dummy_corr, dummy_fields)
    print("3. Ising Multi-Asset Criticality Output:", res_ising)
