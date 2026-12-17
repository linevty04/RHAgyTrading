#!/usr/bin/env python3
"""
Q-Lab Dynamic Kelly Capital Harvester & Profit Recirculation Engine
Hardware Acceleration: NVIDIA GeForce RTX 4080 (16GB GDDR6X, PyTorch CUDA 12.1)

Computes continuous volatility-adjusted dynamic profit targets, First Passage Time (FPT)
distributions, Chandelier volatility trailing stops, and optimal capital recirculation
pathways across all 24 monitored holdings.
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
    HAS_TORCH = False
    HAS_CUDA = False
    DEVICE = None
    torch = None

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "database", "trading_memory.db")
LOG_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "logs", "qlab_harvester.log")

logger = logging.getLogger("harvest-gpu")
logger.setLevel(logging.INFO)


def configure_logging() -> None:
    if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        _fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
        _fh.setFormatter(logging.Formatter("%(asctime)s [HARVEST-GPU] [%(levelname)s] %(message)s"))
        logger.addHandler(_fh)


def _safe_opt_float(val: Any) -> Optional[float]:
    """Safely converts SQL/dict numeric values to finite float, returning None for SQL NULL / invalid."""
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def normalize_asset_volatility(
    annualized_vol: Optional[float] = None,
    vol_of_vol: Optional[float] = None,
    *,
    default_vol: float = 0.35,
) -> float:
    """Single canonical asset-return volatility normalizer used identically by BOTH default DB
    and scheduled explicit-holdings routes (Bug A fix).

    - Prefers measured `annualized_vol` (actual asset return volatility) whenever available.
    - When only legacy `vol_of_vol` is present, applies the exact same bounded normalization
      regardless of whether `holdings` was passed explicitly or loaded from `live_positions`.
    """
    ann = _safe_opt_float(annualized_vol)
    if ann is not None and ann > 0.0:
        return float(min(1.50, max(0.15, ann)))
    vov = _safe_opt_float(vol_of_vol)
    if vov is None or vov <= 0.0:
        return float(default_vol)
    if vov > 0.85:
        return float(min(0.55, max(0.20, vov * 0.22)))
    return float(max(0.20, vov))


class DynamicCapitalHarvester:
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or DEVICE
        dev_str = str(getattr(self.device, "type", self.device) or "").lower()
        self.has_cuda = bool(HAS_CUDA and self.device is not None and dev_str.startswith("cuda"))
        self.gpu_name = torch.cuda.get_device_name(0) if self.has_cuda else "CPU"
        self._ensure_db_table()
        logger.info(f"Initialized DynamicCapitalHarvester on {self.gpu_name} (CUDA: {self.has_cuda})")

    def _ensure_db_table(self):
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                c = conn.cursor()
                # Note: trim_shares/expected_cash are retained alongside target_trim_shares/expected_cash_released
                # as legacy backward-compatibility alias columns queried by service.py and existing schema tests.
                c.execute("""
                CREATE TABLE IF NOT EXISTS qlab_harvest_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    symbol TEXT,
                    shares REAL,
                    entry_cost REAL,
                    current_price REAL,
                    peak_price REAL,
                    dynamic_tp REAL,
                    dynamic_sl REAL,
                    distance_to_tp_pct REAL,
                    unrealized_pnl REAL,
                    unrealized_pnl_pct REAL,
                    annualized_vol_pct REAL,
                    kelly_growth_score REAL,
                    action_signal TEXT,
                    recirculation_destination TEXT,
                    target_trim_shares REAL DEFAULT 0.0,
                    expected_cash_released REAL DEFAULT 0.0,
                    sharpe_rank REAL DEFAULT 0.0,
                    trim_shares REAL DEFAULT 0.0,
                    expected_cash REAL DEFAULT 0.0
                )
                """)
                # Idempotent schema migration adding new columns to existing table
                existing_cols = {r[1] for r in c.execute("PRAGMA table_info(qlab_harvest_signals)").fetchall()}
                for col_name, col_type in [
                    ("target_trim_shares", "REAL DEFAULT 0.0"),
                    ("expected_cash_released", "REAL DEFAULT 0.0"),
                    ("sharpe_rank", "REAL DEFAULT 0.0"),
                    ("trim_shares", "REAL DEFAULT 0.0"),
                    ("expected_cash", "REAL DEFAULT 0.0")
                ]:
                    if col_name not in existing_cols:
                        try:
                            c.execute(f"ALTER TABLE qlab_harvest_signals ADD COLUMN {col_name} {col_type}")
                        except sqlite3.OperationalError:
                            pass

                # Create query index on (symbol, id DESC)
                c.execute("CREATE INDEX IF NOT EXISTS idx_harvest_symbol_id ON qlab_harvest_signals (symbol, id DESC)")
                conn.commit()
        except Exception as e:
            logger.error(f"Error ensuring qlab_harvest_signals table: {e}")

    def simulate_first_passage_times_gpu(
        self,
        prices: torch.Tensor,
        drifts: torch.Tensor,
        vols: torch.Tensor,
        targets: torch.Tensor,
        num_paths: int = 1_000_000,
        time_horizon_days: float = 14.0,
        dt_days: float = 0.05,
        direction: str = "upper",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simulates Monte Carlo paths per asset to estimate the inclusive first-passage probability
        and conditional expected days to reach the boundary (`S0 >= target` for `'upper'`,
        `S0 <= target` for `'lower'`).

        Bug C fix: checks the inclusive t=0 boundary BEFORE drawing the first random increment,
        so `S0 == target` (or already past target) deterministically returns `hit_prob = 1.0`
        and `expected_time = 0.0`.
        """
        steps = max(0, int(time_horizon_days / dt_days))
        N = prices.shape[0]
        work_device = prices.device if hasattr(prices, "device") else self.device
        dtype = prices.dtype if hasattr(prices, "dtype") and prices.is_floating_point() else torch.float32
        prices_w = prices.to(device=work_device, dtype=dtype)
        drifts_w = drifts.to(device=work_device, dtype=dtype)
        vols_w = vols.to(device=work_device, dtype=dtype)
        targets_w = targets.to(device=work_device, dtype=dtype)

        dt_annual = dt_days / 252.0
        sqrt_dt = math.sqrt(dt_annual)

        drift_term = (drifts_w - 0.5 * vols_w**2) * dt_annual
        vol_term = vols_w * sqrt_dt

        is_lower = str(direction or "upper").strip().lower() == "lower"
        # Inclusive time-zero boundary check BEFORE drawing the first random increment!
        initial_hit = (prices_w <= targets_w) if is_lower else (prices_w >= targets_w)
        initial_hit_2d = initial_hit.unsqueeze(1)  # [N, 1]

        log_prices = torch.log(torch.clamp(prices_w, min=1e-12)).unsqueeze(1)
        log_targets = torch.log(torch.clamp(targets_w, min=1e-12)).unsqueeze(1)

        hit_mask = initial_hit_2d.expand(N, num_paths).clone()
        hit_times = torch.where(
            hit_mask,
            torch.zeros((N, num_paths), dtype=dtype, device=work_device),
            torch.full((N, num_paths), fill_value=float(time_horizon_days), dtype=dtype, device=work_device),
        )

        batch_size = 500_000
        if not bool(initial_hit.all()):
            for b_start in range(0, num_paths, batch_size):
                b_end = min(b_start + batch_size, num_paths)
                b_paths = b_end - b_start
                b_log_paths = log_prices.expand(N, b_paths).clone()
                b_hit_mask = hit_mask[:, b_start:b_end]
                b_hit_times = hit_times[:, b_start:b_end]

                for step in range(steps):
                    if bool(b_hit_mask.all()):
                        break
                    z = torch.randn((N, b_paths), dtype=dtype, device=work_device)
                    b_log_paths = b_log_paths + drift_term.unsqueeze(1) + vol_term.unsqueeze(1) * z

                    crossed = (b_log_paths <= log_targets) if is_lower else (b_log_paths >= log_targets)
                    current_hits = crossed & (~b_hit_mask)
                    if bool(current_hits.any()):
                        b_hit_mask = b_hit_mask | current_hits
                        b_hit_times = torch.where(
                            current_hits,
                            torch.tensor((step + 1) * dt_days, dtype=dtype, device=work_device),
                            b_hit_times,
                        )
                hit_mask[:, b_start:b_end] = b_hit_mask
                hit_times[:, b_start:b_end] = b_hit_times

        hit_prob = hit_mask.to(dtype=dtype).mean(dim=1)
        expected_time = torch.where(
            hit_prob > 0.05,
            (hit_times * hit_mask.to(dtype=dtype)).sum(dim=1) / torch.clamp(hit_mask.to(dtype=dtype).sum(dim=1), min=1.0),
            torch.tensor(float(time_horizon_days), dtype=dtype, device=work_device),
        )
        # Ensure exact 0.0 expected_time and 1.0 hit_prob for time-zero hits
        hit_prob = torch.where(initial_hit, torch.ones_like(hit_prob), hit_prob)
        expected_time = torch.where(initial_hit, torch.zeros_like(expected_time), expected_time)
        return hit_prob, expected_time

    def evaluate_holdings(
        self,
        holdings: Optional[List[Dict[str, Any]]] = None,
        current_quotes: Optional[Dict[str, Any]] = None,
        macro_regime: Optional[Dict[str, Any]] = None,
        enforce_live_guards: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Gathers current portfolio positions and calculates dynamic Kelly
        harvesting, approaching-target trims, and profit recirculation parameters.
        """
        t0 = time.time()
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            c = conn.cursor()

            # 1. Fetch experimental positions
            try:
                c.execute("SELECT symbol, shares, entry_price, current_price, take_profit_price, stop_loss_price FROM experimental_positions")
                exp_rows = c.fetchall()
            except sqlite3.OperationalError:
                exp_rows = []

            # 2. Fetch transferred baselines
            try:
                c.execute("SELECT symbol, shares, baseline_cost, notes FROM transferred_cost_baselines")
                trans_rows = c.fetchall()
                trans_baselines = {r[0]: float(r[2]) for r in trans_rows if r[2] is not None}
            except sqlite3.OperationalError:
                trans_baselines = {}

            # 3. Fetch live positions from broker sync or passed holdings parameter
            c.execute("""
                CREATE TABLE IF NOT EXISTS live_positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL,
                    avg_cost REAL,
                    current_price REAL,
                    current_value REAL,
                    unrealized_pnl REAL,
                    unrealized_pnl_pct REAL,
                    updated_at TEXT
                )
            """)
            if holdings is not None:
                live_positions_map = {
                    h["symbol"]: {
                        "shares": float(h.get("shares", 0.0)),
                        "avg_cost": float(h.get("avg_cost", h.get("entry_price", h.get("entry", 0.0)))),
                        "current_price": float(h.get("current_price", h.get("current", 0.0)))
                    }
                    for h in holdings if h.get("symbol")
                }
            else:
                c.execute("SELECT symbol, shares, avg_cost, current_price FROM live_positions")
                live_rows = c.fetchall()
                live_positions_map = {r[0]: {"shares": float(r[1]), "avg_cost": float(r[2]), "current_price": float(r[3])} for r in live_rows}

                # Auto-sync broker positions via PortfolioMonitor if live_positions is empty
                if not live_positions_map:
                    try:
                        try:
                            from .quant_analyzer import RobinhoodBridge
                            from .portfolio_monitor import PortfolioMonitor
                        except ImportError:
                            from quant_analyzer import RobinhoodBridge
                            from portfolio_monitor import PortfolioMonitor
                        with RobinhoodBridge() as bridge:
                            pm = PortfolioMonitor(bridge)
                            pm.get_portfolio_status()
                        c.execute("SELECT symbol, shares, avg_cost, current_price FROM live_positions")
                        live_rows = c.fetchall()
                        live_positions_map = {r[0]: {"shares": float(r[1]), "avg_cost": float(r[2]), "current_price": float(r[3])} for r in live_rows}
                        logger.info(f"Auto-synced {len(live_positions_map)} live broker positions via PortfolioMonitor")
                    except Exception as e:
                        logger.warning(f"Failed to auto-sync live positions via PortfolioMonitor: {e}")

            if current_quotes:
                for q_sym, q_data in current_quotes.items():
                    if q_sym in live_positions_map:
                        px = 0.0
                        if isinstance(q_data, dict):
                            px = float(q_data.get("last_trade_price") or q_data.get("current_price") or q_data.get("price") or 0.0)
                        elif isinstance(q_data, (int, float)):
                            px = float(q_data)
                        if px > 0:
                            live_positions_map[q_sym]["current_price"] = px

            # 4. Fetch position highs
            try:
                c.execute("SELECT symbol, peak_price FROM position_highs")
                highs = {r[0]: float(r[1]) for r in c.fetchall() if r[1] is not None}
            except sqlite3.OperationalError:
                highs = {}

            # 5. Fetch latest signals for volatility, momentum, and Ising avalanche susceptibility
            sig_cols = {r[1] for r in c.execute("PRAGMA table_info(qlab_signals)").fetchall()}
            has_ann_vol_col = "annualized_vol" in sig_cols
            has_synth_col = "is_synthetic" in sig_cols
            if has_ann_vol_col:
                sel_sql = (
                    "SELECT symbol, compound_evidence_score, quantum_expected_return, vol_of_vol, "
                    "current_price, bates_expected_price, ising_susceptibility, annualized_vol"
                    + (", is_synthetic" if has_synth_col else "")
                    + " FROM qlab_signals"
                )
            else:
                sel_sql = (
                    "SELECT symbol, compound_evidence_score, quantum_expected_return, vol_of_vol, "
                    "current_price, bates_expected_price, ising_susceptibility"
                    + (", is_synthetic" if has_synth_col else "")
                    + " FROM qlab_signals"
                )
            c.execute(sel_sql)
            latest_signals = {}
            for r in c.fetchall():
                sym = r[0]
                if has_synth_col:
                    synth_val = r[8] if has_ann_vol_col else r[7]
                    if synth_val is not None and int(synth_val) != 0:
                        continue
                cur_p = _safe_opt_float(r[4]) or 1.0
                bates_p = _safe_opt_float(r[5]) or cur_p
                implied_drift = (bates_p - cur_p) / cur_p if cur_p > 0 else 0.15
                q_drift = _safe_opt_float(r[2]) or 0.0
                drift = max(implied_drift, q_drift, 0.08)
                raw_vov = _safe_opt_float(r[3])
                raw_ann_vol = _safe_opt_float(r[7]) if has_ann_vol_col else None
                # Bug A fix: identical volatility normalization across default DB and scheduled explicit routes!
                vol = normalize_asset_volatility(annualized_vol=raw_ann_vol, vol_of_vol=raw_vov, default_vol=0.35)
                score = _safe_opt_float(r[1]) or 50.0
                ising_chi = _safe_opt_float(r[6]) or 0.0

                latest_signals[sym] = {
                    "score": score,
                    "drift": drift,
                    "vol": vol,
                    "vol_of_vol": raw_vov if raw_vov is not None else 0.35,
                    "annualized_vol": raw_ann_vol,
                    "latest_price": cur_p,
                    "bates_expected_price": bates_p,
                    "ising_susceptibility": ising_chi
                }

            # 6. Fetch QTPO latest optimal allocations for weight delta comparison
            qtpo_allocations = {}
            try:
                c.execute("""
                    SELECT top_holding, top_weight 
                    FROM qlab_portfolio_optimization 
                    WHERE timestamp = (
                        SELECT MAX(timestamp) FROM qlab_portfolio_optimization
                        WHERE top_holding NOT LIKE 'SYM%' AND top_holding NOT LIKE 'ASSET%' AND top_holding != 'NONE'
                    )
                """)
                qtpo_allocations = {r[0]: float(r[1]) for r in c.fetchall() if r[0]}
            except Exception as e:
                logger.warning(f"Could not load QTPO allocations: {e}")

            # 6b. Enrich latest_signals with OSINT radar & 15-min discovery.db catalyst drift
            try:
                tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "osint_radar_signals" in tables:
                    seen_osint = set()
                    for sym, bias, veto in c.execute("SELECT symbol, composite_bias, risk_veto FROM osint_radar_signals ORDER BY id DESC LIMIT 100").fetchall():
                        if sym and sym not in seen_osint:
                            seen_osint.add(sym)
                            sig = latest_signals.setdefault(sym, {"score": 50.0, "drift": 0.12, "vol": 0.35, "latest_price": 0.0, "bates_expected_price": 0.0, "ising_susceptibility": 0.0})
                            if veto:
                                sig["drift"] = -0.25
                                sig["score"] = max(10.0, sig["score"] - 30.0)
                            elif bias:
                                sig["drift"] = max(-0.20, min(0.85, sig["drift"] + float(bias) * 0.10))
                                sig["score"] = max(10.0, min(99.0, sig["score"] + float(bias) * 8.0))
                disc_db_path = os.path.join(os.path.dirname(DB_PATH), "discovery.db")
                if os.path.exists(disc_db_path):
                    with closing(sqlite3.connect(f"file:{disc_db_path}?mode=ro", uri=True, timeout=30.0)) as d_conn:
                        d_conn.execute("PRAGMA busy_timeout=30000;")
                        d_cur = d_conn.cursor()
                        now_dt_utc = datetime.now(timezone.utc)
                        cutoff_24h = (now_dt_utc - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                        now_iso_utc = now_dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                        try:
                            cat_rows = d_cur.execute(
                                "SELECT symbol, SUM(direction * score) FROM catalysts WHERE REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') >= ? AND (expires_at IS NULL OR expires_at = '' OR REPLACE(REPLACE(expires_at, ' ', 'T'), 'Z', '+00:00') > ?) GROUP BY symbol",
                                (cutoff_24h, now_iso_utc)
                            ).fetchall()
                        except sqlite3.OperationalError:
                            cat_rows = d_cur.execute("SELECT symbol, SUM(direction * score) FROM catalysts GROUP BY symbol").fetchall()
                        for sym, net_cat in cat_rows:
                            if sym and net_cat is not None and sym in latest_signals:
                                adj = max(-0.10, min(0.15, float(net_cat) * 0.04))
                                latest_signals[sym]["drift"] = max(-0.20, min(0.85, latest_signals[sym]["drift"] + adj))
            except Exception as e:
                logger.debug(f"Optional OSINT/discovery enrichment skipped: {e}")

        holdings_dict = {}

        # Map tactical position overrides ONLY for symbols verified active in live_positions_map
        # Bug B fix: handle SQL NULLs safely before float conversion (preserve None for absent tp/sl)
        tactical_info = {}
        for r in exp_rows:
            sym = r[0]
            if not sym:
                continue
            entry = _safe_opt_float(r[2]) or 0.0
            cur = _safe_opt_float(r[3]) or 0.0
            tp = _safe_opt_float(r[4])
            sl = _safe_opt_float(r[5])
            if sym in live_positions_map and live_positions_map[sym]["shares"] > 1e-6:
                tactical_info[sym] = {"entry": entry, "cur": cur, "tp": tp, "sl": sl}

        # Build holdings strictly from live active broker positions (no phantom positions can ever leak)
        for sym, live_info in live_positions_map.items():
            shs = live_info["shares"]
            if shs <= 1e-6:
                continue

            entry = live_info["avg_cost"]
            if entry <= 0.01 and sym in trans_baselines:
                entry = trans_baselines[sym]

            cur = live_info["current_price"] if live_info["current_price"] > 0 else entry
            if cur <= 0:
                cur = latest_signals.get(sym, {}).get("latest_price", entry)
            peak = highs.get(sym, max(cur, entry))

            if sym in tactical_info:
                pos_type = "TACTICAL"
                fixed_tp = tactical_info[sym]["tp"]
                fixed_sl = tactical_info[sym]["sl"]
            elif sym in trans_baselines and live_info["avg_cost"] <= 0.01:
                pos_type = "TRANSFERRED"
                fixed_tp = round(entry * 1.15, 2)
                fixed_sl = round(entry * 0.92, 2)
            else:
                pos_type = "CORE_SWING"
                fixed_tp = round(entry * 1.12, 2) if entry > 0 else round(cur * 1.12, 2)
                fixed_sl = round(entry * 0.93, 2) if entry > 0 else round(cur * 0.93, 2)

            holdings_dict[sym] = {
                "type": pos_type,
                "shares": shs,
                "entry_cost": entry if entry > 0 else cur,
                "current_price": cur,
                "peak_price": peak,
                "fixed_tp": fixed_tp,
                "fixed_sl": fixed_sl
            }

        # Compute total live portfolio value
        total_port_val = sum(h["shares"] * h["current_price"] for h in holdings_dict.values())
        if total_port_val <= 0:
            total_port_val = 1.0

        # Compute individual holding Sharpe estimates & percentile rank [0.0, 1.0]
        holding_sharpes = {}
        for sym, h in holdings_dict.items():
            sig = latest_signals.get(sym, {})
            cur_p = h["current_price"]
            bates_p = sig.get("bates_expected_price", cur_p)
            q_drift = sig.get("drift", 0.15)
            vol = sig.get("vol", 0.35)
            score = sig.get("score", 50.0)

            # Annualized 14-day implied drift from Bates expected price
            implied_drift = ((bates_p - cur_p) / cur_p) * (252.0 / 14.0) if cur_p > 0 else 0.15
            exp_annual_ret = 0.5 * max(implied_drift, -0.20) + 0.3 * q_drift + 0.2 * ((score - 50.0) / 100.0)
            holding_sharpe = (exp_annual_ret - 0.045) / max(vol, 0.15)
            holding_sharpes[sym] = holding_sharpe

        # Sort and assign percentile rank [0.0, 1.0]
        sorted_by_sharpe = sorted(holding_sharpes.items(), key=lambda x: x[1])
        N_holdings = len(sorted_by_sharpe)
        sharpe_rank_map = {}
        for rank_idx, (sym, _) in enumerate(sorted_by_sharpe):
            sharpe_rank_map[sym] = round(rank_idx / max(N_holdings - 1, 1), 3)

        # Vectorized GPU Computation
        symbols = list(holdings_dict.keys())
        N = len(symbols)
        if N == 0:
            return {"status": "no_holdings"}

        cur_prices_list = []
        entries_list = []
        peaks_list = []
        drifts_list = []
        vols_list = []
        scores_list = []
        ising_chis_list = []

        for sym in symbols:
            h = holdings_dict[sym]
            sig = latest_signals.get(sym, {"score": 50.0, "drift": 0.15, "vol": 0.35, "ising_susceptibility": 0.0})
            cur_prices_list.append(h["current_price"])
            entries_list.append(h["entry_cost"])
            peaks_list.append(h["peak_price"])
            drifts_list.append(sig["drift"])
            vols_list.append(sig["vol"])
            scores_list.append(sig["score"])
            ising_chis_list.append(sig.get("ising_susceptibility", 0.0))

        if self.has_cuda:
            t_cur = torch.tensor(cur_prices_list, dtype=torch.float32, device=self.device)
            t_entry = torch.tensor(entries_list, dtype=torch.float32, device=self.device)
            t_peak = torch.tensor(peaks_list, dtype=torch.float32, device=self.device)
            t_drift = torch.tensor(drifts_list, dtype=torch.float32, device=self.device)
            t_vol = torch.tensor(vols_list, dtype=torch.float32, device=self.device)
            t_score = torch.tensor(scores_list, dtype=torch.float32, device=self.device)
            t_chi = torch.tensor(ising_chis_list, dtype=torch.float32, device=self.device)

            # Volatility-Scaled Dynamic Take-Profit Target (1.5 sigma to 2.2 sigma move over 14 days)
            # High-vol assets get wider profit capture bands; low-vol get tighter rapid harvesting
            tp_mult = 1.0 + torch.clamp(0.025 + 0.30 * t_vol * math.sqrt(14.0 / 252.0), min=0.020, max=0.25)
            t_dynamic_tp = t_entry * tp_mult

            # Chandelier Volatility Trailing Stop Loss from Peak Price
            # Tighter stop for low-vol/stagnant assets, appropriate breathing room for high-beta
            sl_dist = torch.clamp(0.018 + 0.18 * t_vol, min=0.015, max=0.085)
            # Experiment 4: If Ising Susceptibility chi > 12.0 (critical avalanche regime), tighten stop loss distance by 35%
            sl_dist = torch.where(t_chi > 12.0, sl_dist * 0.65, sl_dist)
            sl_mult = 1.0 - sl_dist
            t_dynamic_sl = t_peak * sl_mult

            # For Tactical positions, anchor to their verified tactical profit targets unless avalanche stop is tighter.
            # Bug B fix: ONLY override computed volatility trailing stop when fixed_sl is explicitly positive!
            for idx, sym in enumerate(symbols):
                if holdings_dict[sym]["type"] == "TACTICAL":
                    f_tp = holdings_dict[sym].get("fixed_tp")
                    f_sl = holdings_dict[sym].get("fixed_sl")
                    if f_tp is not None and f_tp > 0.0:
                        t_dynamic_tp[idx] = f_tp
                    if f_sl is not None and f_sl > 0.0:
                        t_dynamic_sl[idx] = max(float(f_sl), float(t_dynamic_sl[idx]))

            # First Passage Time simulation
            hit_prob, exp_days = self.simulate_first_passage_times_gpu(
                prices=t_cur,
                drifts=t_drift,
                vols=t_vol,
                targets=t_dynamic_tp,
                num_paths=1_000_000,
                time_horizon_days=14.0
            )

            dynamic_tp = t_dynamic_tp.cpu().numpy()
            dynamic_sl = t_dynamic_sl.cpu().numpy()
            probs = hit_prob.cpu().numpy()
            days = exp_days.cpu().numpy()
        else:
            tp_mult = 1.0 + np.clip(0.025 + 0.30 * np.array(vols_list) * math.sqrt(14.0 / 252.0), 0.020, 0.25)
            dynamic_tp = np.array(entries_list) * tp_mult
            sl_dist = np.clip(0.018 + 0.18 * np.array(vols_list), 0.015, 0.085)
            sl_dist = np.where(np.array(ising_chis_list) > 12.0, sl_dist * 0.65, sl_dist)
            dynamic_sl = np.array(peaks_list) * (1.0 - sl_dist)
            for idx, sym in enumerate(symbols):
                if holdings_dict[sym]["type"] == "TACTICAL":
                    f_tp = holdings_dict[sym].get("fixed_tp")
                    f_sl = holdings_dict[sym].get("fixed_sl")
                    if f_tp is not None and f_tp > 0.0:
                        dynamic_tp[idx] = f_tp
                    if f_sl is not None and f_sl > 0.0:
                        dynamic_sl[idx] = max(float(f_sl), float(dynamic_sl[idx]))
            probs = np.full(N, 0.5)
            days = np.full(N, 7.0)

        # Kelly Growth & Recirculation Priority Ranking
        # Higher score = higher priority to retain or allocate into; low/zero = harvest/trim candidate
        use_live_guards = (holdings is None) if enforce_live_guards is None else bool(enforce_live_guards)
        results = []
        now_dt_utc = datetime.now(timezone.utc)
        now_iso = now_dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            c = conn.cursor()
            recent_buy_cooldown_syms = set()
            if use_live_guards:
                try:
                    cutoff_dt = now_dt_utc - timedelta(minutes=30)
                    cutoff_30m_sql = cutoff_dt.strftime("%Y-%m-%dT%H:%M:%S")
                    for b_sym, b_ts in c.execute(
                        "SELECT symbol, created_at FROM trades WHERE LOWER(COALESCE(side,''))='buy' "
                        "AND LOWER(COALESCE(status,'filled')) IN ('filled','executed','closed') "
                        "AND REPLACE(REPLACE(COALESCE(created_at,''), ' ', 'T'), 'Z', '+00:00') >= ?",
                        (cutoff_30m_sql,)
                    ).fetchall():
                        if not b_sym:
                            continue
                        try:
                            import re as _re
                            raw_ts = str(b_ts or "").strip()
                            norm_ts = _re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), raw_ts)
                            if norm_ts.endswith(("Z", "z")):
                                norm_ts = norm_ts[:-1] + "+00:00"
                            norm_ts = _re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", norm_ts)
                            dt_b = datetime.fromisoformat(norm_ts)
                            if dt_b.tzinfo is None:
                                dt_b = dt_b.replace(tzinfo=timezone.utc)
                            if dt_b.astimezone(timezone.utc) >= cutoff_dt:
                                recent_buy_cooldown_syms.add(str(b_sym))
                        except Exception:
                            recent_buy_cooldown_syms.add(str(b_sym))
                except Exception as e:
                    logger.debug(f"Recent buy cooldown lookup skipped: {e}")

            for i, sym in enumerate(symbols):
                h = holdings_dict[sym]
                cur_p = cur_prices_list[i]
                entry_p = entries_list[i]
                peak_p = peaks_list[i]
                tp = round(float(dynamic_tp[i]), 2)
                sl = round(float(dynamic_sl[i]), 2)
                pnl = round((cur_p - entry_p) * h["shares"], 2)
                pnl_pct = round(((cur_p - entry_p) / entry_p) * 100.0, 2)
                dist_to_tp = round(((tp - cur_p) / cur_p) * 100.0, 2)
                vol_pct = round(vols_list[i] * 100.0, 1)

                # Capital Efficiency Score: expected return / expected time * hit probability
                expected_ret = (tp - cur_p) / cur_p
                eff_score = round(float((expected_ret / max(days[i], 1.0)) * probs[i] * 100.0), 3)

                # Calculate current portfolio weight & QTPO delta
                pos_val = h["shares"] * cur_p
                curr_wt_pct = (pos_val / total_port_val) * 100.0
                opt_wt_pct = qtpo_allocations.get(sym, curr_wt_pct)
                qtpo_delta = opt_wt_pct - curr_wt_pct
                s_rank = sharpe_rank_map.get(sym, 0.5)

                # Determine Action Signal & Dynamic Trim Sizing
                action = "MONITOR_HOLD"
                recirc_dest = "HOLD"
                target_trim_shs = 0.0
                in_buy_cooldown = (sym in recent_buy_cooldown_syms)

                min_trim_pnl_pct = 3.0 if use_live_guards else 2.0
                if (cur_p >= tp or dist_to_tp <= 0.6) and pnl_pct >= max(2.5, min_trim_pnl_pct) and not in_buy_cooldown:
                    action = "HARVEST_TAKE_PROFIT"
                    recirc_dest = "ROTATE_INTO_TOP_KELLY (OKLO/IONQ/SMR)"
                    target_trim_shs = float(h["shares"])
                elif cur_p <= sl:
                    action = "STOP_LOSS_EXIT"
                    recirc_dest = "PRESERVE_CASH_AND_ROTATE"
                    target_trim_shs = float(h["shares"])
                elif not in_buy_cooldown and dist_to_tp <= 2.0 and pnl_pct >= min_trim_pnl_pct:
                    action = "APPROACHING_TARGET"
                    recirc_dest = "TRIM_FOR_OPTIONS_AND_KELLY"
                    # Trim 40% of position to lock in gains and release cleared cash
                    if h["shares"] >= 2.0:
                        target_trim_shs = float(max(1, math.floor(h["shares"] * 0.40)))
                    elif h["shares"] == 1.0:
                        target_trim_shs = 0.5
                    else:
                        target_trim_shs = round(h["shares"] * 0.40, 4)
                elif not in_buy_cooldown and (s_rank <= 0.25 or qtpo_delta < -2.0) and pos_val > 50.0 and pnl_pct >= min_trim_pnl_pct:
                    action = "TRIM_LOWER_SHARPE"
                    recirc_dest = "REALLOCATE_TO_HIGH_SHARPE_LEADERS (STZ -> OPTIONS/LW)"
                    # Trim 35% of lower-Sharpe / overweighted asset
                    if h["shares"] >= 2.0:
                        target_trim_shs = float(max(1, math.floor(h["shares"] * 0.35)))
                    elif h["shares"] == 1.0:
                        target_trim_shs = 0.5
                    else:
                        target_trim_shs = round(h["shares"] * 0.35, 4)
                elif not in_buy_cooldown and eff_score < 0.10 and pnl_pct >= min_trim_pnl_pct:
                    action = "TRIM_STAGNANT_CAPITAL"
                    recirc_dest = "ROTATE_INTO_HIGH_BETA_LEADERS"
                    if h["shares"] >= 2.0:
                        target_trim_shs = float(max(1, math.floor(h["shares"] * 0.33)))
                    else:
                        target_trim_shs = round(h["shares"] * 0.33, 4)

                # Cap trim shares at total shares held
                target_trim_shs = min(float(target_trim_shs), float(h["shares"]))
                expected_cash = round(target_trim_shs * cur_p, 2)

                results.append({
                    "symbol": sym,
                    "type": h["type"],
                    "shares": h["shares"],
                    "entry": entry_p,
                    "current": cur_p,
                    "peak": peak_p,
                    "dynamic_tp": tp,
                    "dynamic_sl": sl,
                    "dist_to_tp_pct": dist_to_tp,
                    "pnl": pnl,
                    "pnl_pct": pnl_pct,
                    "vol_pct": vol_pct,
                    "hit_prob": round(float(probs[i] * 100.0), 1),
                    "expected_days": round(float(days[i]), 1),
                    "eff_score": eff_score,
                    "action": action,
                    "recirc_dest": recirc_dest,
                    "target_trim_shares": target_trim_shs,
                    "expected_cash_released": expected_cash,
                    "sharpe_rank": s_rank,
                    "trim_shares": target_trim_shs,
                    "expected_cash": expected_cash
                })

                # Save to SQLite (skip synthetic unit-test symbols on production DB)
                is_prod_db = os.path.normcase(os.path.abspath(DB_PATH)).endswith(os.path.normcase(os.path.join("database", "trading_memory.db")))
                if not (is_prod_db and sym in ("MEGA", "PENNY", "STABLE", "TEST")):
                    c.execute("""
                    INSERT INTO qlab_harvest_signals (
                        timestamp, symbol, shares, entry_cost, current_price, peak_price,
                        dynamic_tp, dynamic_sl, distance_to_tp_pct, unrealized_pnl, unrealized_pnl_pct,
                        annualized_vol_pct, kelly_growth_score, action_signal, recirculation_destination,
                        target_trim_shares, expected_cash_released, sharpe_rank, trim_shares, expected_cash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        now_iso, sym, h["shares"], entry_p, cur_p, peak_p,
                        tp, sl, dist_to_tp, pnl, pnl_pct,
                        vol_pct, eff_score, action, recirc_dest,
                        target_trim_shs, expected_cash, s_rank, target_trim_shs, expected_cash
                    ))

            try:
                prune_cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                c.execute(
                    """DELETE FROM qlab_harvest_signals
                       WHERE id NOT IN (SELECT MAX(id) FROM qlab_harvest_signals GROUP BY symbol)
                         AND (REPLACE(REPLACE(COALESCE(timestamp, ''), ' ', 'T'), 'Z', '+00:00') < ? OR id NOT IN (SELECT id FROM qlab_harvest_signals ORDER BY id DESC LIMIT 2000))""",
                    (prune_cutoff,)
                )
            except Exception as e:
                logger.debug(f"Harvester signal prune skipped: {e}")
            conn.commit()

        elapsed = round(time.time() - t0, 3)
        return {
            "elapsed_sec": elapsed,
            "total_positions": N,
            "holdings": results
        }


def run():
    configure_logging()
    print("=====================================================================")
    print("   Q-LAB DYNAMIC CAPITAL HARVESTER & PROFIT RECIRCULATION (CUDA)")
    print("   Acceleration: NVIDIA GeForce RTX 4080 (1,000,000 FPT Paths/Asset)")
    print("=====================================================================")
    
    harvester = DynamicCapitalHarvester()
    res = harvester.evaluate_holdings()
    
    print(f"[*] Evaluated {res.get('total_positions', 0)} Holdings in {res.get('elapsed_sec', 0.0)}s on CUDA")
    print("\n[Active Holdings Dynamic Target Analysis]:")
    
    # Sort by proximity to target (lowest distance first)
    sorted_holdings = sorted(res.get("holdings", []), key=lambda x: x["dist_to_tp_pct"])
    
    for h in sorted_holdings[:12]:
        act = h["action"]
        trim_str = f" | Trim: {h['target_trim_shares']} shs (~${h['expected_cash_released']:.2f})" if h.get("target_trim_shares", 0.0) > 0 else ""
        print(f"  [{h['symbol']:<5}] Cur: ${h['current']:<6.2f} | Dyn TP: ${h['dynamic_tp']:<6.2f} (Dist: {h['dist_to_tp_pct']:>+5.2f}%) | Dyn SL: ${h['dynamic_sl']:<6.2f} | PnL: {h['pnl_pct']:>+5.2f}% | HitProb: {h['hit_prob']:>4.1f}% | Action: {act}{trim_str}")

    print("\n[Capital Recirculation & Growth Harvesting Recommendations]:")
    harvest_ready = [h for h in sorted_holdings if "HARVEST" in h["action"] or "APPROACHING" in h["action"] or "TRIM" in h["action"]]
    if harvest_ready:
        for hr in harvest_ready:
            print(f"  -> HARVEST ALERT: [{hr['symbol']}] Action: {hr['action']} | Cur: ${hr['current']} | Trim {hr.get('target_trim_shares', 0.0)} shs for ~${hr.get('expected_cash_released', 0.0):.2f}! Reallocation: {hr['recirc_dest']}")
    else:
        print("  -> All positions within dynamic fluctuation bands. Tracking proximity to First Passage boundaries.")

    print("=====================================================================\n")


# Alias for institutional and external modules
QLabDynamicCapitalHarvester = DynamicCapitalHarvester


if __name__ == "__main__":
    run()
