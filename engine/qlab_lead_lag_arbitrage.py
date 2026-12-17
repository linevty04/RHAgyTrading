#!/usr/bin/env python3
"""
Q-Lab Cross-Asset Lead-Lag & Cointegration Statistical Arbitrage Engine
Hardware Acceleration: NVIDIA GeForce RTX 4080 (16GB GDDR6X, PyTorch CUDA 12.1)

Discovers actionable statistical arbitrage and predictive lead-lag alpha across:
1. Directed Granger Information Propagation Tensor (Leaders vs Followers)
2. Ornstein-Uhlenbeck (OU) Cointegrated Spread Mean-Reversion
3. Cross-Asset Residual Momentum & Dynamic Rebalancing Signals
"""

from __future__ import annotations

import os
import sys
import math
import time
import sqlite3
import logging
from contextlib import closing
from datetime import datetime, timezone, timedelta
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
DB_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "database", "trading_memory.db")
LOG_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "logs", "qlab_arbitrage.log")

logger = logging.getLogger("lead-lag-gpu")


def configure_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s [LEAD-LAG-GPU] [%(levelname)s] %(message)s"
    )

# Sector Twin Pairs for Cointegration / Statistical Arbitrage
SECTOR_PAIRS = [
    ("OKLO", "SMR", "AI Modular Nuclear Power"),
    ("RDW", "LUNR", "Space Exploration Infrastructure"),
    ("ARM", "QCOM", "AI Semiconductor & Silicon"),
    ("CRWD", "PLTR", "Cybersecurity & Enterprise AI"),
    ("GLW", "HLIO", "Optical Fiber & Industrial Systems"),
    ("IONQ", "AMD", "Quantum Compute vs GPU High-Perf Compute"),
    ("LEU", "OKLO", "Nuclear Fuel Supply vs SMR Reactor"),
    ("UBER", "HOOD", "FinTech & Mobility Growth Platforms")
]


class LeadLagArbitrageEngine:
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or DEVICE
        self.has_cuda = HAS_CUDA
        self.gpu_name = torch.cuda.get_device_name(0) if self.has_cuda else "CPU"
        self._ensure_db_table()
        logger.info(f"Initialized LeadLagArbitrageEngine on {self.gpu_name} (CUDA: {self.has_cuda})")

    def _ensure_db_table(self):
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                c = conn.cursor()
                c.execute("""
                CREATE TABLE IF NOT EXISTS qlab_lead_lag_arbitrage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    device TEXT,
                    pair_or_asset TEXT,
                    signal_type TEXT,
                    z_score REAL,
                    half_life_hours REAL,
                    lead_lag_latency_mins INTEGER,
                    expected_return_pct REAL,
                    confidence_score REAL,
                    recommended_action TEXT
                )
                """)
                existing_cols = {r[1] for r in c.execute("PRAGMA table_info(qlab_lead_lag_arbitrage)").fetchall()}
                for col_name, col_def in (
                    ("issued_at", "TEXT"),
                    ("due_at", "TEXT"),
                    ("trigger_ts", "TEXT"),
                    ("producer_version", "TEXT"),
                    ("data_vintage", "TEXT"),
                    ("horizon_spec", "TEXT"),
                    ("is_synthetic", "INTEGER DEFAULT 0"),
                    ("observed_as_of", "TEXT"),
                ):
                    if col_name not in existing_cols:
                        try:
                            c.execute(f"ALTER TABLE qlab_lead_lag_arbitrage ADD COLUMN {col_name} {col_def}")
                        except sqlite3.OperationalError:
                            pass
                conn.commit()
        except Exception as e:
            logger.error(f"Error creating qlab_lead_lag_arbitrage table: {e}")

    def compute_lead_lag_tensor_gpu(
        self,
        symbols: List[str],
        returns_matrix: np.ndarray,
        lags: List[int] = [1, 2, 3, 4, 5, 8, 12]
    ) -> Dict[str, Any]:
        """
        Computes 3D Cross-Correlation Tensor C_{ij}(tau) on CUDA across all pairs.
        returns_matrix: shape (T, N)
        """
        T, N = returns_matrix.shape
        if not (self.has_cuda and HAS_TORCH):
            return {"error": "CUDA not available"}

        R = torch.tensor(returns_matrix, dtype=torch.float32, device=self.device) # (T, N)
        # Standardize returns: (R - mean) / std
        R_norm = (R - R.mean(dim=0, keepdim=True)) / (R.std(dim=0, keepdim=True) + 1e-8)

        # Tensor of cross-correlations: shape (len(lags), N, N)
        C_tensor = torch.zeros((len(lags), N, N), dtype=torch.float32, device=self.device)

        for l_idx, tau in enumerate(lags):
            # Target i at time t, Leader j at time t - tau
            # R_t: [tau:, :] -> (T - tau, N)
            # R_{t-tau}: [:T - tau, :] -> (T - tau, N)
            R_t = R_norm[tau:, :]
            R_lag = R_norm[:T - tau, :]
            # Cross correlation: (1 / (T - tau)) * (R_lag.T @ R_t) -> (N, N)
            # C_{j, i}(tau) = corr(R_j(t-tau), R_i(t))
            corr_mat = torch.matmul(R_lag.T, R_t) / float(T - tau)
            C_tensor[l_idx] = corr_mat

        # C_tensor[l_idx, j, i] is correlation between leader j and follower i at lag tau
        max_corr_vals, max_lag_indices = torch.max(C_tensor, dim=0) # (N, N)

        # Compute Net Information Centrality:
        # Outgoing Information Score: sum_i C_{j, i} (how much j leads everyone else)
        # Incoming Information Score: sum_j C_{j, i} (how much i is led by everyone else)
        outgoing_influence = max_corr_vals.sum(dim=1) - torch.diag(max_corr_vals) # (N,)
        incoming_influence = max_corr_vals.sum(dim=0) - torch.diag(max_corr_vals) # (N,)
        net_centrality = outgoing_influence - incoming_influence # positive = leader, negative = follower

        leaders_idx = torch.argsort(net_centrality, descending=True).cpu().numpy()
        lags_arr = np.array(lags)

        leaderboard = []
        for idx in leaders_idx:
            sym = symbols[idx]
            role = "INFORMATION_LEADER" if net_centrality[idx] > 0 else "INFORMATION_FOLLOWER"
            leaderboard.append({
                "symbol": sym,
                "role": role,
                "net_centrality": float(net_centrality[idx].cpu().item()),
                "outgoing_power": float(outgoing_influence[idx].cpu().item()),
                "incoming_sensitivity": float(incoming_influence[idx].cpu().item())
            })

        # Find strongest directional lead-lag pairs
        top_lead_lag_pairs = []
        max_c_np = max_corr_vals.cpu().numpy()
        max_lag_np = max_lag_indices.cpu().numpy()

        for j in range(N):
            for i in range(N):
                if i != j and max_c_np[j, i] > 0.25: # Strong predictive correlation
                    tau_star = lags_arr[max_lag_np[j, i]]
                    top_lead_lag_pairs.append({
                        "leader": symbols[j],
                        "follower": symbols[i],
                        "lag_periods": int(tau_star),
                        "cross_corr": float(max_c_np[j, i])
                    })

        top_lead_lag_pairs.sort(key=lambda x: x["cross_corr"], reverse=True)

        return {
            "leaderboard": leaderboard,
            "top_lead_lag_pairs": top_lead_lag_pairs[:15]
        }

    def compute_cointegration_ou_spreads_gpu(
        self,
        prices_dict: Dict[str, np.ndarray],
        pairs: List[Tuple[str, str, str]]
    ) -> List[Dict[str, Any]]:
        """
        Fits continuous-time Ornstein-Uhlenbeck mean-reverting process to sector pairs:
        dS(t) = theta * (mu - S(t)) * dt + sigma * dW(t)
        on CUDA tensor operations.
        """
        results = []
        dt = 1.0 / 24.0 # hourly frequency in trading days

        for sym_a, sym_b, sector_name in pairs:
            if sym_a not in prices_dict or sym_b not in prices_dict:
                continue

            p_a = prices_dict[sym_a]
            p_b = prices_dict[sym_b]
            min_len = min(len(p_a), len(p_b))
            if min_len < 20:
                continue

            p_a = p_a[-min_len:]
            p_b = p_b[-min_len:]

            log_a = np.log(p_a)
            log_b = np.log(p_b)

            if self.has_cuda and HAS_TORCH:
                t_a = torch.tensor(log_a, dtype=torch.float32, device=self.device)
                t_b = torch.tensor(log_b, dtype=torch.float32, device=self.device)

                # Linear regression: log(p_a) = alpha + beta * log(p_b)
                X = torch.stack([torch.ones_like(t_b), t_b], dim=1) # (min_len, 2)
                # OLS: (X^T X)^{-1} X^T t_a
                XtX = torch.matmul(X.T, X)
                XtY = torch.matmul(X.T, t_a)
                beta_vec = torch.linalg.solve(XtX, XtY) # (2,)
                alpha = beta_vec[0].item()
                beta = beta_vec[1].item()

                # Spread S(t) = log(p_a) - beta * log(p_b) - alpha
                spread = (t_a - beta * t_b - alpha).cpu().numpy()
            else:
                beta = np.cov(log_a, log_b)[0, 1] / np.var(log_b)
                alpha = np.mean(log_a) - beta * np.mean(log_b)
                spread = log_a - beta * log_b - alpha

            # Fit Ornstein-Uhlenbeck AR(1) specification:
            # S_{t+1} = a + b * S_t + epsilon
            S_curr = spread[:-1]
            S_next = spread[1:]
            
            cov_ou = np.cov(S_curr, S_next)
            b = cov_ou[0, 1] / (np.var(S_curr) + 1e-8)
            a = np.mean(S_next) - b * np.mean(S_curr)
            residuals = S_next - (a + b * S_curr)
            sigma_eps = np.std(residuals)

            # OU parameter extraction
            if 0 < b < 1.0:
                theta = -np.log(b) / dt
                half_life_hours = (np.log(2.0) / theta) * 24.0 # in hours
                mu_ou = a / (1.0 - b)
                sigma_ou = sigma_eps / np.sqrt((1.0 - b**2) + 1e-8)
            else:
                theta = 0.1
                half_life_hours = 48.0
                mu_ou = np.mean(spread)
                sigma_ou = np.std(spread) + 1e-6

            curr_spread = spread[-1]
            z_score = float((curr_spread - mu_ou) / (sigma_ou + 1e-8))

            # Action determination based on statistical divergence
            if z_score > 1.75:
                action = f"HARVEST/TRIM {sym_a} (+{z_score:.2f} sigma overvalued) -> ROTATE INTO {sym_b}"
                exp_ret = float(-z_score * sigma_ou * 100.0)
            elif z_score < -1.75:
                action = f"ACCUMULATE {sym_a} ({z_score:.2f} sigma undervalued) -> ROTATE FROM {sym_b}"
                exp_ret = float(-z_score * sigma_ou * 100.0)
            else:
                action = f"NEUTRAL_EQUILIBRIUM (Z: {z_score:+.2f} sigma, in band)"
                exp_ret = float(-z_score * sigma_ou * 50.0)

            confidence = min(99.0, max(45.0, 50.0 + abs(z_score) * 15.0 - (half_life_hours / 10.0)))

            results.append({
                "pair": f"{sym_a}/{sym_b}",
                "sector": sector_name,
                "asset_a": sym_a,
                "asset_b": sym_b,
                "hedge_ratio_beta": round(beta, 4),
                "z_score": round(z_score, 2),
                "half_life_hours": round(half_life_hours, 1),
                "expected_return_pct": round(exp_ret, 2),
                "confidence_score": round(confidence, 1),
                "action": action
            })

        return results

    def save_signals_to_db(
        self,
        lead_lag_res: Dict[str, Any],
        ou_res: List[Dict[str, Any]],
        *,
        is_synthetic: bool = False,
        data_vintage: Optional[str] = None,
        observed_as_of: Optional[str] = None,
        trigger_ts: Optional[str] = None,
        allow_synthetic_persist: bool = False,
    ):
        """Persists findings to SQLite trading_memory.db with Q3/Q4/R10 provenance metadata.

        NEVER persists synthetic sine-wave rows as real observations (skips by default when `is_synthetic=True`).
        """
        if is_synthetic and not allow_synthetic_persist:
            logger.warning("Skipping DB persistence for synthetic lead-lag/OU arbitrage output.")
            return
        try:
            self._ensure_db_table()
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                c = conn.cursor()
                now_dt = datetime.now(timezone.utc)
                now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                obs_iso = observed_as_of or now_iso
                vintage_str = data_vintage or obs_iso
                synth_int = 1 if is_synthetic else 0

                # Record OU Pair Arbitrage signals
                for r in ou_res:
                    hl_hours = float(r.get("half_life_hours") or 24.0)
                    due_iso = (now_dt + timedelta(hours=max(0.25, hl_hours))).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                    c.execute("""
                    INSERT INTO qlab_lead_lag_arbitrage
                    (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                     lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action,
                     issued_at, due_at, trigger_ts, producer_version, data_vintage, horizon_spec,
                     is_synthetic, observed_as_of)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        now_iso,
                        self.gpu_name,
                        r["pair"],
                        "OU_COINTEGRATION_SPREAD",
                        r["z_score"],
                        hl_hours,
                        int(hl_hours * 60),
                        r["expected_return_pct"],
                        r["confidence_score"],
                        r["action"],
                        now_iso,
                        due_iso,
                        r.get("trigger_ts") or trigger_ts or obs_iso,
                        "qlab_lead_lag_ou_v2",
                        vintage_str,
                        f"ou_halflife_{hl_hours:.1f}h",
                        synth_int,
                        obs_iso,
                    ))

                # Record Top Lead-Lag Predictive pairs
                for p in lead_lag_res.get("top_lead_lag_pairs", [])[:5]:
                    lag_mins = int(p["lag_periods"] * 15)
                    due_iso = (now_dt + timedelta(minutes=max(1, lag_mins))).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                    c.execute("""
                    INSERT INTO qlab_lead_lag_arbitrage
                    (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                     lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action,
                     issued_at, due_at, trigger_ts, producer_version, data_vintage, horizon_spec,
                     is_synthetic, observed_as_of)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        now_iso,
                        self.gpu_name,
                        f"{p['leader']}->{p['follower']}",
                        "LEAD_LAG_PROPAGATION",
                        round(p["cross_corr"] * 3.0, 2),
                        round(p["lag_periods"] * 0.25, 1),  # estimated hours
                        lag_mins,  # 15-min intervals
                        round(p["cross_corr"] * 2.5, 2),
                        round(p["cross_corr"] * 100.0, 1),
                        f"MONITOR_BREAKOUT: When {p['leader']} surges, expect {p['follower']} impulse at +{lag_mins}m lag",
                        now_iso,
                        due_iso,
                        p.get("trigger_ts") or trigger_ts,
                        "qlab_lead_lag_tensor_v2",
                        vintage_str,
                        f"lead_lag_{lag_mins}m",
                        synth_int,
                        obs_iso,
                    ))

                conn.commit()
            logger.info("Successfully recorded Lead-Lag Arbitrage findings to database.")
        except Exception as e:
            logger.error(f"Failed to record arbitrage signals to DB: {e}")


def run_arbitrage_analysis():
    """CLI execution for Lead-Lag and Cointegration Arbitrage analysis."""
    configure_logging()
    engine = LeadLagArbitrageEngine()

    # Load recent quotes/signals from SQLite qlab_signals
    with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        c = conn.cursor()
        c.execute("""
        SELECT symbol, current_price, bates_expected_price, compound_evidence_score, neural_sde_regime
        FROM qlab_signals
        ORDER BY compound_evidence_score DESC
        """)
        sig_rows = c.fetchall()

    symbols = [r[0] for r in sig_rows] if sig_rows else [
        "CRWD", "SPY", "MARA", "IONQ", "PLTR", "ARM", "AMD", "HOOD",
        "APLD", "LUNR", "OKLO", "QQQ", "GLW", "SMR", "SNAP", "WBD", "NVO", "MAT", "NU", "LEVI"
    ]

    # Fetch real historical hourly prices from Robinhood
    try:
        from .quant_analyzer import RobinhoodBridge
    except ImportError:
        from quant_analyzer import RobinhoodBridge

    bridge = RobinhoodBridge()
    start_time = (datetime.now(timezone.utc) - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M:%SZ")
    price_series: Dict[str, List[float]] = {}

    target_symbols = symbols[:24]
    for i in range(0, len(target_symbols), 10):
        chunk = target_symbols[i:i+10]
        try:
            res = bridge.call_tool("get_equity_historicals", {
                "symbols": chunk,
                "interval": "hour",
                "bounds": "24_5",
                "start_time": start_time
            })
            data = res.get("structuredContent", {}).get("data", {}) if res else {}
            for item in data.get("results", []):
                sym = item.get("symbol")
                bars = item.get("bars", [])
                closes = []
                for b in bars:
                    try:
                        c_p = float(b.get("close_price") or 0.0)
                        if c_p > 0:
                            closes.append(c_p)
                    except (ValueError, TypeError):
                        continue
                if sym and len(closes) >= 5:
                    price_series[sym] = closes
        except Exception as e:
            logger.warning(f"Error fetching historicals for {chunk}: {e}")
    bridge.close()

    # Filter symbols with valid real series (Q4 / R10: NEVER synthesize correlated sine waves as real observations!)
    valid_symbols = [s for s in target_symbols if s in price_series and len(price_series[s]) >= 5]
    if len(valid_symbols) < 4:
        logger.warning(
            f"Only {len(valid_symbols)} symbols with valid real historicals; aborting lead-lag run instead of synthesizing sine waves."
        )
        return {"status": "insufficient_real_data", "valid_symbols": valid_symbols, "is_synthetic": True}

    min_len = min(len(price_series[s]) for s in valid_symbols)
    prices_matrix = np.array([price_series[s][-min_len:] for s in valid_symbols], dtype=np.float64)
    ret_matrix = (prices_matrix[:, 1:] - prices_matrix[:, :-1]) / prices_matrix[:, :-1]
    returns = ret_matrix.T  # (min_len - 1, N)
    prices_dict = {s: prices_matrix[idx, :] for idx, s in enumerate(valid_symbols)}
    symbols = valid_symbols
    N = len(symbols)

    print("=====================================================================")
    print("   Q-LAB CROSS-ASSET LEAD-LAG & COINTEGRATION ARBITRAGE (CUDA)")
    print(f"   Universe: {N} Assets | Tensor Hardware: {engine.gpu_name}")
    print("=====================================================================")

    # 1. Lead-Lag Tensor
    t0 = time.time()
    lead_lag_res = engine.compute_lead_lag_tensor_gpu(symbols, returns, lags=[1, 2, 3, 4, 6, 8])
    t_ll = time.time() - t0

    # 2. Cointegration Spreads
    t1 = time.time()
    ou_res = engine.compute_cointegration_ou_spreads_gpu(prices_dict, SECTOR_PAIRS)
    t_ou = time.time() - t1

    # Save to SQLite
    engine.save_signals_to_db(lead_lag_res, ou_res)

    print(f"\n[*] CUDA Lead-Lag Tensor finished in {t_ll*1000:.1f}ms")
    print("[Top Information Leaders (Market Drivers)]:")
    for l in lead_lag_res["leaderboard"][:5]:
        print(f"  [{l['symbol']:<5}] Role: {l['role']:<21} | Net Centrality: {l['net_centrality']:>+6.2f} | Outgoing Power: {l['outgoing_power']:>5.2f}")

    print("\n[Predictive Lead-Lag Momentum Propagation Pairs]:")
    for p in lead_lag_res["top_lead_lag_pairs"][:5]:
        print(f"  Leader {p['leader']:<5} -> Follower {p['follower']:<5} | Lag: {p['lag_periods']*15:>2} mins | Cross-Corr: {p['cross_corr']:.3f}")

    print(f"\n[*] CUDA Cointegration & OU Spread Mean-Reversion in {t_ou*1000:.1f}ms:")
    print("[Sector Twin Pair Arbitrage Opportunities]:")
    for r in ou_res:
        flag = "[DIVERGENCE]" if abs(r["z_score"]) >= 1.75 else "[IN-BAND]"
        print(f"  [{r['pair']:<10}] {flag:<12} | Z: {r['z_score']:>+5.2f} sigma | Half-Life: {r['half_life_hours']:>4.1f}h | Exp Ret: {r['expected_return_pct']:>+5.1f}%")
        print(f"    Action: {r['action']}")

    print("=====================================================================")


if __name__ == "__main__":
    run_arbitrage_analysis()
