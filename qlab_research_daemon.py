#!/usr/bin/env python3
"""
Q-Lab Autonomous GPU Stochastic Research Daemon.
Continuously runs high-wattage background quantitative experiments,
multi-million-path Bates-Kou Jump-Diffusion SDEs, Deep Neural SDE training,
and Hawkes point-process simulations on NVIDIA GeForce RTX 4080 (16GB VRAM).

Writes real-time compounded evidence vectors to SQLite 'qlab_signals'
to compound supporting evidence for both the Core 14-Day Swing Campaign
and the Fast Tactical JAV-ZeroShot Trading Segment.
"""

import os
import sys
import time
import argparse
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Any, Optional

import numpy as np

ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")
sys.path.append(ENGINE_DIR)

from quant_analyzer import RobinhoodBridge, extract_current_price
from qlab_gpu_engine import QLabGPUEngine, HAS_TORCH, HAS_CUDA

try:
    import torch
except ImportError:
    torch = None

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "qlab_research.log")
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database", "trading_memory.db")

logger = logging.getLogger("qlab-daemon")


def configure_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s [Q-LAB-DAEMON] [%(levelname)s] %(message)s"
    )

# Universe of assets to continuously simulate
CORE_SYMBOLS = ["WBD", "NVO", "MAT", "NU", "LEVI", "T", "QXO", "TIC"]
TACTICAL_SYMBOLS = ["SNAP", "SOFI", "UBER", "PLTR", "HOOD", "APLD", "AMD", "COIN", "MARA", "IONQ"]
TRANSFERRED_HIGH_MOMENTUM = [
    "OKLO", "SMR", "LEU", "RDW", "CRWD", "ARM", "GLW", "LUNR",
    "SPCX", "EDIT", "STDN", "HLIO", "USAR", "NNE", "QCOM"
]
MACRO_BENCHMARKS = ["QQQ", "SPY"]


class QLabResearchDaemon:
    def __init__(self, bridge: Optional[RobinhoodBridge] = None):
        self.bridge = bridge or RobinhoodBridge()
        self.engine = QLabGPUEngine()
        self.running = True

    def fetch_historical_series_batch(self, symbols: List[str], hours_back: int = 72) -> Dict[str, List[float]]:
        """
        Pulls recent OHLCV hourly bars using get_equity_historicals.
        """
        price_series = {}
        start_time = (datetime.now(timezone.utc) - timedelta(hours=hours_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
        
        # Query in chunks of up to 10 symbols
        for i in range(0, len(symbols), 10):
            chunk = symbols[i:i+10]
            try:
                res = self.bridge.call_tool("get_equity_historicals", {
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
                            c = float(b.get("close_price") or 0.0)
                            if c > 0:
                                closes.append(c)
                        except (ValueError, TypeError):
                            continue
                    if sym and closes:
                        price_series[sym] = closes
            except Exception as e:
                logger.warning("Error fetching historicals for %s: %s", chunk, e)
                
        return price_series

    def execute_research_cycle(self, sim_paths: int = 2_000_000) -> Dict[str, Any]:
        """
        Executes one full GPU simulation pass across the monitored universe.
        """
        cycle_start = time.perf_counter()
        # Dynamically discover all live positions and transferred holdings
        dynamic_syms = set()
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                live_rows = conn.execute("SELECT DISTINCT symbol FROM live_positions").fetchall()
                trans_rows = conn.execute("SELECT DISTINCT symbol FROM transferred_cost_baselines").fetchall()
            dynamic_syms.update(r[0] for r in live_rows if r[0])
            dynamic_syms.update(r[0] for r in trans_rows if r[0])
        except Exception:
            pass

        all_symbols = sorted(list(set(CORE_SYMBOLS + TACTICAL_SYMBOLS + TRANSFERRED_HIGH_MOMENTUM + MACRO_BENCHMARKS) | dynamic_syms))
        
        print(f"\n=======================================================")
        print(f"  Q-LAB GPU RESEARCH CYCLE: NVIDIA RTX 4080 (16GB VRAM)")
        print(f"  Target Universe: {len(all_symbols)} Symbols | Paths: {sim_paths:,}")
        print(f"  Timestamp: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"=======================================================")
        logger.info("Starting Q-Lab GPU research cycle across %d symbols...", len(all_symbols))

        # 1. Fetch live quotes in batch
        quote_res = self.bridge.call_tool("get_equity_quotes", {"symbols": all_symbols})
        quote_data = quote_res.get("structuredContent", {}).get("data", {}) if quote_res else {}
        quotes = {}
        for r in quote_data.get("results", []):
            q = r.get("quote", {})
            sym = q.get("symbol")
            if sym:
                quotes[sym] = extract_current_price(q)

        # 2. Fetch recent price bar history
        price_history_map = self.fetch_historical_series_batch(all_symbols, hours_back=72)
        qqq_history = price_history_map.get("QQQ", [])

        # 3. Run high-speed GPU stochastic simulations
        simulated_count = 0
        skipped_insufficient_history = 0
        total_paths_run = 0
        cycle_signals = []
        observed_cycle_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")

        for sym in all_symbols:
            curr_p = quotes.get(sym)
            if not curr_p or curr_p <= 0:
                continue

            hist = price_history_map.get(sym, [])
            if len(hist) < 5:
                # R10 fix: NEVER fabricate 5 fake prices when observations are missing!
                skipped_insufficient_history += 1
                logger.warning(
                    "Skipping %s in Q-Lab research daemon: only %d observed bars (< 5 required); will not synthesize fake history.",
                    sym,
                    len(hist),
                )
                continue

            sig = self.engine.evaluate_compound_signal(
                symbol=sym,
                current_price=curr_p,
                price_history=hist,
                market_history=qqq_history if len(hist) == len(qqq_history) else None,
                num_sim_paths=sim_paths,
                is_synthetic=False,
                observed_as_of=observed_cycle_iso,
            )
            simulated_count += 1
            total_paths_run += sig.get("sim_paths", sim_paths)
            cycle_signals.append(sig)

            # Display high-conviction signals including Quantum Wavepacket and Rough Bergomi
            burst_pct = sig["prob_burst_1hr"] * 100.0
            qm_pct = sig.get("quantum_tunnel_prob", 0.0) * 100.0
            rb_pct = sig.get("rbergomi_burst_prob", 0.0) * 100.0
            print(f"  [{sym:<5}] Px: ${sig['current_price']:>7.2f} | Bates Exp: ${sig['bates_expected_price']:>7.2f} | P(Burst 1h): {burst_pct:>5.1f}% | QM-Tun: {qm_pct:>4.1f}% | rBergomi: {rb_pct:>4.1f}% | Hawkes: {sig['hawkes_branching_ratio']:>4.2f} | Hurst: {sig['hurst_exponent']:>4.2f} | Score: {sig['compound_evidence_score']:>5.1f} | SDE: {sig['neural_sde_regime']}")

        # 4. Multi-Asset Thermodynamic Ising Spin-Glass Criticality Simulation (100,000 GPU Replicas)
        valid_syms = [s["symbol"] for s in cycle_signals]
        ising_regime = "PARAMAGNETIC_CHOP_EQUILIBRIUM"
        ising_chi = 1.0
        if len(valid_syms) >= 3:
            # Build cross-asset correlation matrix
            n_v = len(valid_syms)
            corr_mat = np.eye(n_v)
            series_lengths = [len(price_history_map.get(s, [])) for s in valid_syms]
            min_len = min(series_lengths) if series_lengths else 0
            if min_len >= 5:
                data_matrix = np.array([price_history_map[s][-min_len:] for s in valid_syms], dtype=np.float64)
                ret_matrix = np.diff(data_matrix, axis=1) / data_matrix[:, :-1]
                corr_mat = np.corrcoef(ret_matrix)
                corr_mat = np.nan_to_num(corr_mat, nan=0.0)
            
            # Map sentiment/catalyst fields
            catalyst_map = {s["symbol"]: (s["compound_evidence_score"] - 50.0) / 50.0 for s in cycle_signals}
            
            ising_res = self.engine.ising_engine.simulate_criticality(
                symbols=valid_syms,
                correlation_matrix=corr_mat,
                catalyst_fields=catalyst_map,
                num_replicas=100_000,
                mcmc_sweeps=50
            )
            ising_regime = ising_res["critical_regime"]
            ising_chi = ising_res["susceptibility_chi"]
            print(f"\n[*] Ising Criticality (100k Replicas): M = {ising_res['mean_magnetization']:+.3f} | Chi = {ising_res['susceptibility_chi']:.2f} | U4 = {ising_res['binder_cumulant_u4']:.2f} | Phase: {ising_regime}")

            # Update ising regime in DB for all symbols in cycle
            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cur = conn.cursor()
                    cur.execute("UPDATE qlab_signals SET ising_cluster_regime = ?, ising_susceptibility = ?", (ising_regime, ising_chi))
                    conn.commit()
            except Exception as e:
                logger.warning("Error updating ising fields in DB: %s", e)

        duration = time.perf_counter() - cycle_start
        vram_allocated_gb = 0.0
        vram_reserved_gb = 0.0
        if HAS_TORCH and HAS_CUDA:
            vram_allocated_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
            vram_reserved_gb = round(torch.cuda.memory_reserved() / (1024 ** 3), 3)

        print(f"\n[*] GPU Telemetry: Simulated {simulated_count} tickers | Total Paths: {total_paths_run:,} | VRAM: {vram_allocated_gb:.2f}GB alloc / {vram_reserved_gb:.2f}GB res | Duration: {duration:.2f}s")
        logger.info("Completed Q-Lab cycle: %d assets, %d paths in %.2fs. VRAM: %.2fGB", simulated_count, total_paths_run, duration, vram_allocated_gb)

        # Record simulation log in database
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                cur = conn.cursor()
                cur.execute("""
                    INSERT INTO qlab_simulation_logs (timestamp, assets_simulated, total_paths, vram_used_gb, duration_sec)
                    VALUES (?, ?, ?, ?, ?)
                """, (datetime.now(timezone.utc).isoformat(), simulated_count, total_paths_run, vram_allocated_gb, round(duration, 2)))
                conn.commit()
        except Exception as e:
            logger.warning("Error saving simulation log: %s", e)

        return {
            "assets_simulated": simulated_count,
            "skipped_insufficient_history": skipped_insufficient_history,
            "total_paths": total_paths_run,
            "vram_gb": vram_allocated_gb,
            "duration_sec": round(duration, 2),
            "signals": cycle_signals,
            "ising_regime": ising_regime
        }

    def run_continuous(self, interval_sec: int = 90, sim_paths: int = 2_000_000):
        """Runs the research loop indefinitely with a pause between iterations."""
        print(f"[*] Starting Q-Lab Research Daemon in CONTINUOUS background mode (Interval: {interval_sec}s)...")
        while self.running:
            try:
                self.execute_research_cycle(sim_paths=sim_paths)
            except Exception as e:
                logger.error("Exception during Q-Lab research cycle: %s", e, exc_info=True)
                print(f"[!] Error in research cycle: {e}")
            
            print(f"[*] Cooling GPU tensor cores. Next research sweep in {interval_sec} seconds...")
            time.sleep(interval_sec)

    def close(self):
        self.running = False
        if self.bridge:
            self.bridge.close()


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser(description="Q-Lab GPU Stochastic Research Daemon")
    parser.add_argument("--once", action="store_true", help="Run a single simulation cycle and exit")
    parser.add_argument("--interval", type=int, default=90, help="Interval in seconds between continuous cycles")
    parser.add_argument("--paths", type=int, default=2_000_000, help="Number of Monte Carlo paths per ticker (default: 2,000,000)")
    args = parser.parse_args()

    bridge = RobinhoodBridge()
    daemon = QLabResearchDaemon(bridge)
    try:
        if args.once:
            daemon.execute_research_cycle(sim_paths=args.paths)
        else:
            daemon.run_continuous(interval_sec=args.interval, sim_paths=args.paths)
    finally:
        daemon.close()
