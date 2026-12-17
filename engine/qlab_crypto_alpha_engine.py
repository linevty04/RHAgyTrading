#!/usr/bin/env python3
"""
Q-Lab 24/7 Crypto Alpha & Equity Reopening Predictor Engine
Hardware Acceleration: NVIDIA GeForce RTX 4080 (16GB GDDR6X, PyTorch CUDA 12.1)

Monitors continuous 24/7 crypto liquidity on Robinhood (BTC, ETH, SOL), extracting
weekend price discovery momentum, volatility regimes, and cross-market spillover beta
to forecast Sunday 8:00 PM EDT and Monday 04:00 AM EDT equity reopening gap directions
for high-beta portfolio holdings (APLD, IONQ, MARA, ARM, CRWD).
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
from typing import Dict, List, Any, Optional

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
    from .quant_analyzer import RobinhoodBridge
except ImportError:
    from quant_analyzer import RobinhoodBridge

DB_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "database", "trading_memory.db")
LOG_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "logs", "qlab_crypto.log")

logger = logging.getLogger("crypto-gpu")


def configure_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s [CRYPTO-GPU] [%(levelname)s] %(message)s"
    )

CRYPTO_SYMBOLS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HIGH_BETA_EQUITY = ["APLD", "IONQ", "MARA", "ARM", "CRWD", "OKLO"]


class CryptoAlphaEngine:
    def __init__(self, bridge: Optional[RobinhoodBridge] = None, device: Optional[torch.device] = None):
        self.bridge = bridge or RobinhoodBridge()
        self.owns_bridge = bridge is None
        self.device = device or DEVICE
        self.has_cuda = HAS_CUDA
        self.gpu_name = torch.cuda.get_device_name(0) if self.has_cuda else "CPU"
        self._ensure_db_table()
        logger.info(f"Initialized CryptoAlphaEngine on {self.gpu_name} (CUDA: {self.has_cuda})")

    def _ensure_db_table(self):
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                c = conn.cursor()
                c.execute("""
                CREATE TABLE IF NOT EXISTS qlab_crypto_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    device TEXT,
                    btc_mark REAL,
                    btc_change_pct REAL,
                    eth_mark REAL,
                    eth_change_pct REAL,
                    sol_mark REAL,
                    sol_change_pct REAL,
                    crypto_composite_momentum REAL,
                    weekend_discovery_drift_pct REAL,
                    predicted_equity_gap_bias TEXT,
                    predicted_gap_pct REAL,
                    confidence_score REAL
                )
                """)
                existing_cols = {r[1] for r in c.execute("PRAGMA table_info(qlab_crypto_signals)").fetchall()}
                for col_name, col_def in (
                    ("target_basket", "TEXT"),
                    ("model_version", "TEXT"),
                    ("producer_version", "TEXT"),
                    ("horizon_spec", "TEXT"),
                    ("is_synthetic", "INTEGER DEFAULT 0"),
                    ("observed_as_of", "TEXT"),
                ):
                    if col_name not in existing_cols:
                        try:
                            c.execute(f"ALTER TABLE qlab_crypto_signals ADD COLUMN {col_name} {col_def}")
                        except sqlite3.OperationalError:
                            pass
                conn.commit()
        except Exception as e:
            logger.error(f"Error ensuring qlab_crypto_signals table: {e}")

    def fetch_crypto_quotes(self) -> Dict[str, Dict[str, float]]:
        """Fetches live quotes for BTC, ETH, and SOL from Robinhood MCP."""
        try:
            res = self.bridge.call_tool("get_crypto_quotes", {
                "symbols": CRYPTO_SYMBOLS,
                "rhs_account_number": "YOUR_RH_ACCOUNT_ID"
            })
            quotes = {}
            if res and "structuredContent" in res:
                results = res["structuredContent"].get("data", {}).get("results", [])
            elif res and "data" in res:
                results = res["data"].get("results", [])
            else:
                results = []

            for item in results:
                raw_sym = item.get("symbol", "")
                mark = float(item.get("mark_price") or item.get("bid_price") or 0.0)
                open_p = float(item.get("open_price") or mark)
                bid = float(item.get("bid_price") or 0.0)
                ask = float(item.get("ask_price") or 0.0)
                
                chg_pct = ((mark - open_p) / open_p * 100.0) if open_p > 0 else 0.0
                spread_pct = ((ask - bid) / mark * 100.0) if mark > 0 and ask > bid else 0.0
                
                quotes[raw_sym] = {
                    "mark": mark,
                    "open": open_p,
                    "change_pct": chg_pct,
                    "bid": bid,
                    "ask": ask,
                    "spread_pct": spread_pct
                }
            return quotes
        except Exception as e:
            logger.error(f"Failed to fetch crypto quotes: {e}")
            return {}

    def compute_cross_market_alpha(
        self,
        quotes: Dict[str, Dict[str, float]],
        *,
        is_synthetic: Optional[bool] = None,
        observed_as_of: Optional[str] = None,
        persist: bool = True,
        persist_synthetic: bool = False,
    ) -> Dict[str, Any]:
        """
        Uses PyTorch CUDA on RTX 4080 to calculate high-frequency cross-market
        beta spillovers and gap predictions for next regular equity reopening.

        Q1 / R10 invariants:
        - Persists explicit `target_basket` and `model_version` on every row.
        - NEVER silently substitutes hardcoded bullish fallback prices stamped as real observations!
          Missing live crypto quotes mark `is_synthetic=True` and skip persistence by default.
        """
        t0 = time.time()
        btc_raw = quotes.get("BTCUSD") or quotes.get("BTC-USD")
        eth_raw = quotes.get("ETHUSD") or quotes.get("ETH-USD")
        sol_raw = quotes.get("SOLUSD") or quotes.get("SOL-USD")

        missing_real = any(
            not isinstance(q_i, dict) or float(q_i.get("mark") or 0.0) <= 0.0
            for q_i in (btc_raw, eth_raw, sol_raw)
        )
        synthetic_flag = bool(is_synthetic) if is_synthetic is not None else bool(missing_real)

        if missing_real:
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
            logger.warning("Incomplete live crypto quotes (missing BTC/ETH/SOL); skipping real signal persistence.")
            return {
                "status": "missing_live_quotes",
                "elapsed_sec": round(time.time() - t0, 3),
                "is_synthetic": True,
                "persisted": False,
                "target_basket": ",".join(HIGH_BETA_EQUITY),
                "model_version": "qlab_crypto_alpha_v2",
                "producer_version": "qlab_crypto_alpha_engine_v2",
                "horizon_spec": "next_regular_open_gap",
                "observed_as_of": observed_as_of or now_iso,
                "btc": btc_raw or {},
                "eth": eth_raw or {},
                "sol": sol_raw or {},
                "composite_momentum_pct": 0.0,
                "bias": "UNAVAILABLE_NO_QUOTES",
                "confidence": 0.0,
                "avg_predicted_gap_pct": 0.0,
                "gap_forecasts": {},
            }

        btc = btc_raw
        eth = eth_raw
        sol = sol_raw

        btc_chg = float(btc["change_pct"])
        eth_chg = float(eth["change_pct"])
        sol_chg = float(sol["change_pct"])

        # Vectorized GPU Tensor calculation
        if self.has_cuda:
            chgs = torch.tensor([btc_chg, eth_chg, sol_chg], dtype=torch.float32, device=self.device)
            # Market Capitalization Weights for aggregate crypto momentum: BTC 60%, ETH 25%, SOL 15%
            weights = torch.tensor([0.60, 0.25, 0.15], dtype=torch.float32, device=self.device)
            comp_mom = (chgs * weights).sum().item()

            # Beta sensitivity vectors for equity holdings against crypto weekend sentiment:
            # MARA: 2.2 beta, APLD: 1.4 beta, IONQ: 1.2 beta, ARM: 0.9 beta, CRWD: 0.6 beta, OKLO: 1.1 beta
            equity_betas = torch.tensor([1.4, 1.2, 2.2, 0.9, 0.6, 1.1], dtype=torch.float32, device=self.device)
            predicted_gaps = comp_mom * equity_betas * 0.45  # Empirical weekend-to-equity spillover decay factor
            gaps_np = predicted_gaps.cpu().numpy()
        else:
            comp_mom = 0.60 * btc_chg + 0.25 * eth_chg + 0.15 * sol_chg
            equity_betas = [1.4, 1.2, 2.2, 0.9, 0.6, 1.1]
            gaps_np = np.array([comp_mom * b * 0.45 for b in equity_betas])

        # Categorize bias
        if comp_mom > 0.8:
            bias = "STRONG_BULLISH_GAP"
            conf = min(0.65 + comp_mom * 0.05, 0.92)
        elif comp_mom > 0.2:
            bias = "MODERATE_BULLISH_GAP"
            conf = 0.72
        elif comp_mom < -0.8:
            bias = "STRONG_BEARISH_GAP"
            conf = min(0.65 + abs(comp_mom) * 0.05, 0.92)
        elif comp_mom < -0.2:
            bias = "MODERATE_BEARISH_GAP"
            conf = 0.70
        else:
            bias = "NEUTRAL_EQUILIBRIUM"
            conf = 0.58

        avg_predicted_gap = float(np.mean(gaps_np))
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
        target_basket = ",".join(HIGH_BETA_EQUITY)
        model_version = "qlab_crypto_alpha_v2"
        producer_version = "qlab_crypto_alpha_engine_v2"
        horizon_spec = "next_regular_open_gap"
        obs_iso = observed_as_of or now_iso
        persisted = False

        # Save to SQLite ONLY for observed non-synthetic inputs (unless persist_synthetic=True explicitly requested)
        if persist and (not synthetic_flag or persist_synthetic):
            try:
                self._ensure_db_table()
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    c = conn.cursor()
                    c.execute("""
                    INSERT INTO qlab_crypto_signals (
                        timestamp, device, btc_mark, btc_change_pct, eth_mark, eth_change_pct,
                        sol_mark, sol_change_pct, crypto_composite_momentum, weekend_discovery_drift_pct,
                        predicted_equity_gap_bias, predicted_gap_pct, confidence_score,
                        target_basket, model_version, producer_version, horizon_spec, is_synthetic, observed_as_of
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        now_iso,
                        self.gpu_name,
                        float(btc["mark"]), btc_chg,
                        float(eth["mark"]), eth_chg,
                        float(sol["mark"]), sol_chg,
                        comp_mom,
                        comp_mom,
                        bias,
                        avg_predicted_gap,
                        conf,
                        target_basket,
                        model_version,
                        producer_version,
                        horizon_spec,
                        1 if synthetic_flag else 0,
                        obs_iso,
                    ))
                    conn.commit()
                    persisted = True
            except Exception as e:
                logger.error(f"Error saving qlab_crypto_signals: {e}")

        gap_forecasts = {}
        for sym, gap_val in zip(HIGH_BETA_EQUITY, gaps_np):
            gap_forecasts[sym] = round(float(gap_val), 2)

        elapsed = round(time.time() - t0, 3)
        return {
            "elapsed_sec": elapsed,
            "btc": btc,
            "eth": eth,
            "sol": sol,
            "composite_momentum_pct": round(comp_mom, 2),
            "bias": bias,
            "confidence": round(conf * 100.0, 1),
            "avg_predicted_gap_pct": round(avg_predicted_gap, 2),
            "gap_forecasts": gap_forecasts,
            "target_basket": target_basket,
            "model_version": model_version,
            "producer_version": producer_version,
            "horizon_spec": horizon_spec,
            "is_synthetic": synthetic_flag,
            "observed_as_of": obs_iso,
            "persisted": persisted,
        }

    def close(self):
        if self.owns_bridge and self.bridge:
            self.bridge.close()


def run():
    print("=====================================================================")
    print("   Q-LAB 24/7 CRYPTO ALPHA & EQUITY REOPENING PREDICTOR (CUDA)")
    print("   Hardware: NVIDIA GeForce RTX 4080 (Tensor Cores / PyTorch)")
    print("=====================================================================")

    engine = CryptoAlphaEngine()
    try:
        quotes = engine.fetch_crypto_quotes()
        if not quotes:
            print("[!] Warning: Could not fetch live crypto quotes. Skipping synthetic fallback persistence.")
            return

        res = engine.compute_cross_market_alpha(quotes)

        btc = res["btc"]
        eth = res["eth"]
        sol = res["sol"]

        print(f"[*] Live Crypto Ingestion & CUDA Tensor compute in {res['elapsed_sec']}s")
        print("\n[Real-Time 24/7 Weekend Crypto Discovery Quotes]:")
        print(f"  BTC-USD: ${btc['mark']:>9.2f} | 24h Change: {btc['change_pct']:>+5.2f}% | Spread: {btc.get('spread_pct', 0.0):.2f}%")
        print(f"  ETH-USD: ${eth['mark']:>9.2f} | 24h Change: {eth['change_pct']:>+5.2f}% | Spread: {eth.get('spread_pct', 0.0):.2f}%")
        print(f"  SOL-USD: ${sol['mark']:>9.2f} | 24h Change: {sol['change_pct']:>+5.2f}% | Spread: {sol.get('spread_pct', 0.0):.2f}%")

        print(f"\n[Cross-Market Spillover Alpha to Sunday 8:00 PM Reopening]:")
        print(f"  Composite Momentum: {res['composite_momentum_pct']:>+5.2f}% | Regime: {res['bias']} (Conf: {res['confidence']}%)")
        print(f"  Avg High-Beta Predicted Gap: {res['avg_predicted_gap_pct']:>+5.2f}%")

        print("\n[Sunday Reopening Gap Forecasts by Ticker]:")
        for sym, gap in res["gap_forecasts"].items():
            dir_str = "[GAP UP]" if gap > 0 else "[GAP DOWN]" if gap < 0 else "[FLAT]"
            print(f"  [{sym:<5}] Reopening Gap Forecast: {gap:>+5.2f}% {dir_str}")

        print("=====================================================================\n")
    finally:
        engine.close()


if __name__ == "__main__":
    run()
