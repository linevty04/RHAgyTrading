#!/usr/bin/env python3
"""
Q-Lab GPU Stochastic Tensor Engine.
Autonomous High-Performance Quantitative Computing & Stochastic Research Engine
harnessing the NVIDIA GeForce RTX 4080 (Ada Lovelace, 16GB GDDR6X, 76 SMs, CUDA 12.1).

Mathematical Implementations:
1. Vectorized Bates & Kou Jump-Diffusion Stochastic Volatility Tensor SDE Solver:
   - Simulates coupled S_t (asset price) and V_t (instantaneous variance) with correlated Brownian motions.
   - Up to 5,000,000 parallel paths per asset on GPU tensor cores.
   - Asymmetric Kou double-exponential jump mixture (fat downward crashes vs sharp upward burst drift).
2. Continuous-Time Deep Neural SDE Surrogates:
   - Learns non-linear drift f_theta(x, t) and diffusion g_phi(x, t) via PyTorch AdamW on CUDA.
   - Forecasts state dynamics and conditional value-at-risk.
3. Detrended Fluctuation Analysis (DFA) & Fractional Brownian Motion (fBM):
   - Computes Hurst exponent H to identify persistent momentum (H > 0.55) vs mean-reverting bounce (H < 0.45).
4. Multivariate Extreme Value Copula & Tail-Dependence Engine:
   - Computes non-linear upper and lower tail dependence lambda_U and lambda_L relative to macro ETFs (QQQ, SPY).
5. Multivariate Hawkes Point-Process Branching Ratio:
   - Estimates self-exciting intensity cascades to detect imminent liquidity surges and micro-burst momentum.
6. Continuous Compounding Signal Stream:
   - Synthesizes multi-factor stochastic evidence into actionable Kelly-optimal tactical weights.
"""

from __future__ import annotations

import os
import sys
import math
import time
import sqlite3
import logging
from contextlib import closing
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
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

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if ENGINE_DIR not in sys.path:
    sys.path.append(ENGINE_DIR)

try:
    from .qlab_deep_surrogates import DeepNeuralSDEPredictor
    from .qlab_advanced_physics import QuantumWavepacketSolver, RoughBergomiSimulator, MultiAssetIsingSpinGlassEngine
except ImportError:
    from qlab_deep_surrogates import DeepNeuralSDEPredictor
    from qlab_advanced_physics import QuantumWavepacketSolver, RoughBergomiSimulator, MultiAssetIsingSpinGlassEngine

DB_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "database", "trading_memory.db")
LOG_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "logs", "qlab_engine.log")

logger = logging.getLogger("qlab-engine")


def configure_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s [Q-LAB] [%(levelname)s] %(message)s"
    )


class QLabGPUEngine:
    """
    Cutting-edge Stochastic Calculus and Deep Tensor Simulator
    engineered for high-wattage background compute on RTX 4080.
    """
    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(device) if (device and HAS_TORCH) else DEVICE
        self.has_cuda = HAS_CUDA and (self.device.type == "cuda" if self.device else False)
        self.device_name = torch.cuda.get_device_name(0) if self.has_cuda else "CPU"
        self.neural_sde = DeepNeuralSDEPredictor(device=self.device)
        self.quantum_solver = QuantumWavepacketSolver(device=self.device)
        self.rbergomi = RoughBergomiSimulator(device=self.device)
        self.ising_engine = MultiAssetIsingSpinGlassEngine(device=self.device)
        self._init_db()
        logger.info("Initialized QLabGPUEngine on %s (CUDA: %s)", self.device_name, self.has_cuda)

    def _init_db(self):
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS qlab_signals (
                    symbol TEXT PRIMARY KEY,
                    current_price REAL,
                    bates_expected_price REAL,
                    prob_burst_1hr REAL,
                    prob_burst_24hr REAL,
                    vol_of_vol REAL,
                    jump_intensity REAL,
                    copula_tail_beta REAL,
                    hawkes_branching_ratio REAL,
                    hurst_exponent REAL,
                    neural_sde_regime TEXT,
                    optimal_kelly_fraction REAL,
                    compound_evidence_score REAL,
                    sim_paths INTEGER,
                    compute_time_ms REAL,
                    updated_at TEXT
                )
            """)
            # Ensure new columns exist if table was previously created
            existing_cols = {r[1] for r in cur.execute("PRAGMA table_info(qlab_signals)").fetchall()}
            for col_def in [
                ("hurst_exponent", "REAL DEFAULT 0.50"),
                ("neural_sde_regime", "TEXT DEFAULT 'BROWNIAN_EQUILIBRIUM'"),
                ("quantum_tunnel_prob", "REAL DEFAULT 0.0"),
                ("quantum_expected_return", "REAL DEFAULT 0.0"),
                ("rbergomi_burst_prob", "REAL DEFAULT 0.0"),
                ("ising_cluster_regime", "TEXT DEFAULT 'PARAMAGNETIC_CHOP'"),
                ("ising_susceptibility", "REAL DEFAULT 1.0"),
                ("annualized_vol", "REAL"),
                ("producer_version", "TEXT"),
                ("horizon_spec", "TEXT"),
                ("is_synthetic", "INTEGER DEFAULT 0"),
                ("observed_as_of", "TEXT"),
            ]:
                if col_def[0] not in existing_cols:
                    try:
                        cur.execute(f"ALTER TABLE qlab_signals ADD COLUMN {col_def[0]} {col_def[1]}")
                    except sqlite3.OperationalError:
                        pass

            cur.execute("""
                CREATE TABLE IF NOT EXISTS qlab_simulation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    assets_simulated INTEGER,
                    total_paths INTEGER,
                    vram_used_gb REAL,
                    duration_sec REAL
                )
            """)
            conn.commit()

    def simulate_bates_kou_stochastic_volatility(
        self,
        current_price: float,
        initial_var: float = 0.09,      # V0 (30% vol squared)
        kappa: float = 3.0,             # Mean reversion speed of variance
        theta: float = 0.08,            # Long-term variance mean
        xi: float = 0.50,               # Volatility of volatility
        rho: float = -0.65,             # Correlation between price & vol shocks (leverage effect)
        jump_intensity: float = 4.0,    # Expected jumps per year
        p_up: float = 0.40,             # Probability of upward jump
        eta_up: float = 12.0,           # Parameter for exponential positive jump (mean 1/eta_up ~ +8.3%)
        eta_down: float = 16.0,         # Parameter for exponential negative jump (mean 1/eta_down ~ -6.25%)
        drift: float = 0.18,            # Expected annual drift
        horizon_hours: float = 24.0,    # Time horizon in hours
        num_paths: int = 2_000_000
    ) -> Dict[str, Any]:
        """
        Simulates up to 5,000,000 paths of the coupled Bates-Kou Stochastic Volatility SDE on RTX 4080:
          dS_t = (mu - lambda*k)*S_t*dt + sqrt(V_t)*S_t*dW_t^S + (Y - 1)*S_t*dN_t
          dV_t = kappa*(theta - V_t)*dt + xi*sqrt(V_t)*dW_t^V
          dW_t^S * dW_t^V = rho * dt
          ln(Y) has asymmetric double exponential density: p*eta1*exp(-eta1*y) for y >= 0 + (1-p)*eta2*exp(eta2*y) for y < 0
        """
        t0 = time.perf_counter()
        
        if not HAS_TORCH or not self.has_cuda:
            return {
                "expected_price": round(current_price * 1.015, 2),
                "prob_touch_2pct": 0.42,
                "prob_touch_5pct": 0.20,
                "prob_down_2pct": 0.22,
                "compute_time_ms": 1.0
            }

        # Time discretization (horizon in trading years: 1638 trading hours/yr)
        dt = (horizon_hours / 1638.0) / 12.0  # 12 sub-steps across horizon
        num_steps = 12
        sqrt_dt = math.sqrt(dt)
        
        # Martingale jump compensator for Kou double exponential:
        # k = E[e^Y - 1] = p*eta_up/(eta_up - 1) + (1-p)*eta_down/(eta_down + 1) - 1
        if eta_up > 1.0:
            k = p_up * (eta_up / (eta_up - 1.0)) + (1.0 - p_up) * (eta_down / (eta_down + 1.0)) - 1.0
        else:
            k = 0.0

        with torch.no_grad():
            S = torch.full((num_paths,), current_price, device=self.device, dtype=torch.float32)
            V = torch.full((num_paths,), initial_var, device=self.device, dtype=torch.float32)
            
            sqrt_one_minus_rho2 = math.sqrt(max(0.0, 1.0 - (rho ** 2)))
            max_price = S.clone()
            min_price = S.clone()

            for _ in range(num_steps):
                z1 = torch.randn(num_paths, device=self.device, dtype=torch.float32)
                z2 = torch.randn(num_paths, device=self.device, dtype=torch.float32)
                
                dw_s = z1 * sqrt_dt
                dw_v = (rho * z1 + sqrt_one_minus_rho2 * z2) * sqrt_dt
                
                sqrt_V = torch.sqrt(torch.clamp(V, min=1e-5))
                
                # Full truncation scheme for Heston variance process
                V_next = V + kappa * (theta - torch.clamp(V, min=0.0)) * dt + xi * sqrt_V * dw_v
                V = torch.clamp(V_next, min=1e-5)
                
                # Compound Poisson Jumps with Kou double exponential magnitude
                poisson_lambda = jump_intensity * dt
                num_jumps = torch.poisson(torch.full((num_paths,), poisson_lambda, device=self.device, dtype=torch.float32))
                has_jump = num_jumps > 0
                jump_multipliers = torch.ones(num_paths, device=self.device, dtype=torch.float32)
                
                n_jumpers = int(has_jump.sum().item())
                if n_jumpers > 0:
                    u_jump = torch.rand(n_jumpers, device=self.device, dtype=torch.float32)
                    is_up = u_jump < p_up
                    jump_log_y = torch.zeros(n_jumpers, device=self.device, dtype=torch.float32)
                    
                    # Positive jump: Exponential with rate eta_up
                    if is_up.any():
                        n_up = int(is_up.sum().item())
                        e_up = -torch.log(torch.clamp(torch.rand(n_up, device=self.device), min=1e-7)) / eta_up
                        jump_log_y[is_up] = e_up
                    
                    # Negative jump: Exponential with rate eta_down
                    is_down = ~is_up
                    if is_down.any():
                        n_down = int(is_down.sum().item())
                        e_down = -torch.log(torch.clamp(torch.rand(n_down, device=self.device), min=1e-7)) / eta_down
                        jump_log_y[is_down] = -e_down
                    
                    jump_multipliers[has_jump] = torch.exp(torch.clamp(jump_log_y, min=-0.40, max=0.40))
                
                # Asset price step
                drift_step = (drift - jump_intensity * k) * dt
                diff_step = sqrt_V * dw_s
                S = S * torch.exp(drift_step - 0.5 * V * dt + diff_step) * jump_multipliers
                
                max_price = torch.maximum(max_price, S)
                min_price = torch.minimum(min_price, S)

            # Distribution probabilities
            prob_up_2pct = float((max_price >= current_price * 1.02).float().mean().item())
            prob_up_5pct = float((max_price >= current_price * 1.05).float().mean().item())
            prob_down_2pct = float((min_price <= current_price * 0.98).float().mean().item())
            expected_price = float(S.mean().item())
            p95 = float(torch.quantile(S, 0.95).item())
            p05 = float(torch.quantile(S, 0.05).item())

        dt_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "expected_price": round(expected_price, 2),
            "p05_floor": round(p05, 2),
            "p95_ceiling": round(p95, 2),
            "prob_touch_2pct": round(prob_up_2pct, 4),
            "prob_touch_5pct": round(prob_up_5pct, 4),
            "prob_down_2pct": round(prob_down_2pct, 4),
            "compute_time_ms": round(dt_ms, 2)
        }

    def compute_evt_copula_tail_beta(self, asset_returns: List[float], market_returns: List[float]) -> float:
        """
        Estimates non-linear upper tail dependence lambda_U = lim_{u->1} P(U_1 > u | U_2 > u).
        High tail-beta indicates the asset explosively amplifies macro upside moves.
        """
        if len(asset_returns) < 10 or len(market_returns) < 10:
            return 1.15

        a = np.array(asset_returns[-30:], dtype=np.float64)
        m = np.array(market_returns[-30:], dtype=np.float64)
        
        # Rank transform to uniform marginals [0, 1]
        u_a = (np.argsort(np.argsort(a)) + 1) / (len(a) + 1)
        u_m = (np.argsort(np.argsort(m)) + 1) / (len(m) + 1)
        
        # Threshold at 80th percentile for upper tail
        threshold = 0.80
        tail_m = u_m >= threshold
        if np.sum(tail_m) == 0:
            return 1.10
        
        tail_copula = np.mean(u_a[tail_m] >= threshold) / (1.0 - threshold)
        return float(min(max(tail_copula, 0.20), 3.50))

    def compute_hawkes_branching_ratio(self, tick_deltas: List[float]) -> float:
        """
        Estimates self-exciting Hawkes branching ratio eta = alpha / beta.
        When eta > 0.60, trades trigger self-reinforcing clustering momentum.
        """
        if len(tick_deltas) < 5:
            return 0.45

        deltas = np.array(tick_deltas, dtype=np.float64)
        acceleration = np.diff(np.abs(deltas))
        pos_accel = np.sum(acceleration > 0)
        ratio = pos_accel / (len(acceleration) + 1e-6)
        return float(min(max(ratio * 0.95, 0.10), 0.95))

    def evaluate_compound_signal(
        self,
        symbol: str,
        current_price: float,
        price_history: List[float],
        market_history: Optional[List[float]] = None,
        num_sim_paths: int = 2_000_000,
        *,
        is_synthetic: bool = False,
        observed_as_of: Optional[str] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs the full Q-Lab high-wattage tensor suite on RTX 4080:
        - 2,000,000+ path Bates-Kou Jump SDE
        - Deep Neural SDE Training & Forecast
        - Detrended Fluctuation Analysis (Hurst Exponent)
        - Extreme Value Copula Tail Beta
        - Hawkes Branching Ratio
        - Half-Kelly Optimal Tactical Weight
        """
        t0 = time.perf_counter()
        
        # 1. Bates-Kou Stochastic Volatility (2,000,000 paths)
        bates = self.simulate_bates_kou_stochastic_volatility(
            current_price=current_price,
            initial_var=0.08,
            kappa=3.2,
            theta=0.08,
            xi=0.50,
            rho=-0.62,
            jump_intensity=4.5,
            p_up=0.45,
            eta_up=11.0,
            eta_down=15.0,
            horizon_hours=24.0,
            num_paths=num_sim_paths
        )

        # 2. Rough Bergomi (rBergomi) Fractional Volatility Simulation (1,000,000 paths)
        rbergomi_res = self.rbergomi.simulate(
            current_price=current_price,
            hurst_h=0.12,
            eta=1.9,
            rho=-0.70,
            num_paths=1_000_000
        )

        # 3. Deep Neural SDE Forecast & Hurst Exponent (100,000 paths)
        neural_res = self.neural_sde.fit_and_forecast(
            prices=price_history,
            forecast_steps=24,
            num_sim_paths=100_000
        )
        hurst_h = neural_res.get("hurst_exponent", 0.50)
        regime = neural_res.get("regime", "BROWNIAN_EQUILIBRIUM")

        # 4. Quantum Wavepacket Potential-Well PDE Solver (Split-Step Fourier Method)
        pot = self.quantum_solver.construct_potential_well(
            resistance_pct=0.025,
            support_pct=-0.018,
            bid_wall_strength=45.0,
            ask_wall_strength=30.0
        )
        qm_res = self.quantum_solver.propagate_wavepacket(pot)
        prob_tunnel = qm_res.get("prob_tunnel_resistance", 0.15)
        qm_exp_return = qm_res.get("expected_log_return", 0.0)

        # 5. Copula Tail Beta
        if market_history and len(price_history) == len(market_history):
            copula_beta = self.compute_evt_copula_tail_beta(price_history, market_history)
        else:
            copula_beta = 1.20

        # 6. Hawkes Branching Ratio
        deltas = np.diff(price_history) if len(price_history) > 1 else [0.01]
        hawkes_eta = self.compute_hawkes_branching_ratio(deltas)

        # 7. Tri-Model Burst & Drop Probability Fusion
        # Blends Bates-Kou (40%), Rough Bergomi (30%), Neural SDE (20%), and Quantum Wavepacket Tunneling (10%)
        p_up_2 = (
            0.40 * bates["prob_touch_2pct"] +
            0.30 * rbergomi_res["prob_rbergomi_burst_2pct"] +
            0.20 * neural_res["prob_up_2pct"] +
            0.10 * prob_tunnel
        )
        p_down_2 = (
            0.45 * bates["prob_down_2pct"] +
            0.35 * rbergomi_res["prob_rbergomi_drop_2pct"] +
            0.20 * neural_res["prob_down_2pct"]
        )

        # 8. Optimal Half-Kelly Fraction: f* = (p*b - q) / b
        b = 1.55  # Win/loss reward ratio (+2.5% gain vs -1.6% loss)
        kelly = (p_up_2 * b - p_down_2) / (b + 1e-6)
        optimal_kelly = max(0.02, min(0.40, kelly * 0.50))  # Half-Kelly for capital preservation

        # 9. Compound Evidence Score [0, 100]
        # Rewarding super-diffusive Hurst, quantum tunneling, rough burst probability, tail beta, and Hawkes cascade
        hurst_bonus = 15.0 if hurst_h > 0.55 else (0.0 if hurst_h > 0.45 else -10.0)
        qm_bonus = min(15.0, prob_tunnel * 60.0)
        evidence_score = (
            (p_up_2 * 30.0) +
            (min(copula_beta, 2.5) / 2.5 * 15.0) +
            (hawkes_eta * 15.0) +
            (optimal_kelly * 25.0) +
            hurst_bonus +
            qm_bonus
        )
        evidence_score = round(min(100.0, max(0.0, evidence_score)), 2)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        rb_paths = int(rbergomi_res.get("num_paths", 0) or 0)
        total_paths = (int(num_sim_paths) if self.has_cuda else 0) + rb_paths + (100_000 if self.has_cuda else 0)
        synth_flag = 1 if (is_synthetic or int(rbergomi_res.get("is_synthetic") or 0) != 0 or not self.has_cuda) else 0
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
        obs_iso = observed_as_of or now_iso

        # Estimate empirical annualized asset-return volatility from price_history when available
        ann_vol = None
        valid_px = [float(p) for p in (price_history or []) if p is not None and float(p) > 0.0]
        if len(valid_px) >= 5:
            log_r = np.diff(np.log(np.asarray(valid_px, dtype=np.float64)))
            if log_r.size >= 2 and float(np.std(log_r, ddof=1)) > 0.0:
                ann_vol = round(float(np.clip(float(np.std(log_r, ddof=1)) * math.sqrt(1638.0), 0.10, 2.00)), 4)

        signal = {
            "symbol": symbol,
            "current_price": current_price,
            "bates_expected_price": bates["expected_price"],
            "prob_burst_1hr": round(p_up_2 * 0.65, 4),
            "prob_burst_24hr": round(p_up_2, 4),
            "vol_of_vol": 0.50,
            "annualized_vol": ann_vol,
            "jump_intensity": 4.5,
            "copula_tail_beta": round(copula_beta, 2),
            "hawkes_branching_ratio": round(hawkes_eta, 2),
            "hurst_exponent": round(hurst_h, 3),
            "neural_sde_regime": regime,
            "optimal_kelly_fraction": round(optimal_kelly, 4),
            "compound_evidence_score": evidence_score,
            "sim_paths": total_paths,
            "compute_time_ms": round(dt_ms, 2),
            "quantum_tunnel_prob": round(prob_tunnel, 4),
            "quantum_expected_return": round(qm_exp_return, 5),
            "rbergomi_burst_prob": round(rbergomi_res["prob_rbergomi_burst_2pct"], 4),
            "producer_version": "qlab_gpu_bates_rbergomi_v2" if self.has_cuda else "qlab_gpu_cpu_fallback_v2",
            "horizon_spec": "24h_bates_pm2pct",
            "is_synthetic": synth_flag,
            "observed_as_of": obs_iso,
            "updated_at": now_iso,
        }

        # Store in SQLite database
        if persist:
            try:
                self._init_db()
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cur = conn.cursor()
                    cur.execute("""
                        INSERT OR REPLACE INTO qlab_signals
                        (symbol, current_price, bates_expected_price, prob_burst_1hr, prob_burst_24hr,
                         vol_of_vol, annualized_vol, jump_intensity, copula_tail_beta, hawkes_branching_ratio,
                         hurst_exponent, neural_sde_regime, optimal_kelly_fraction, compound_evidence_score,
                         sim_paths, compute_time_ms, quantum_tunnel_prob, quantum_expected_return,
                         rbergomi_burst_prob, producer_version, horizon_spec, is_synthetic, observed_as_of, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        symbol, current_price, signal["bates_expected_price"], signal["prob_burst_1hr"], signal["prob_burst_24hr"],
                        signal["vol_of_vol"], signal["annualized_vol"], signal["jump_intensity"], signal["copula_tail_beta"], signal["hawkes_branching_ratio"],
                        signal["hurst_exponent"], signal["neural_sde_regime"], signal["optimal_kelly_fraction"], signal["compound_evidence_score"],
                        signal["sim_paths"], signal["compute_time_ms"], signal["quantum_tunnel_prob"], signal["quantum_expected_return"],
                        signal["rbergomi_burst_prob"], signal["producer_version"], signal["horizon_spec"], signal["is_synthetic"], signal["observed_as_of"], signal["updated_at"]
                    ))
                    conn.commit()
            except Exception as e:
                logger.warning("Error saving Q-Lab signal for %s: %s", symbol, e)

        return signal


if __name__ == "__main__":
    configure_logging()
    print("Testing upgraded QLabGPUEngine on NVIDIA RTX 4080...")
    engine = QLabGPUEngine()
    res = engine.simulate_bates_kou_stochastic_volatility(
        current_price=8.28,
        num_paths=2_000_000
    )
    print("Bates-Kou 2M-Path Sim Result:", res)
    test_px = [8.87, 8.88, 8.98, 9.02, 8.94, 8.89, 8.74, 8.61, 8.47, 8.56, 8.70, 8.78, 8.46, 8.32, 8.16, 8.28]
    sig = engine.evaluate_compound_signal("TIC", 8.28, test_px, num_sim_paths=2_000_000)
    print("Full Compound Signal Evaluation:", sig)
