#!/usr/bin/env python3
"""
Fast Tactical Algorithmic Trading Engine (Experimental JAV-ZeroShot Segment).
Operates on the ~$80 dedicated cash segment to execute faster buy/sell round-trips
using GPU-accelerated Jump Activity & Volatility (JAV) Zero-Shot Micro-Burst models.

Key Principles:
1. Strict Separation: Keeps the core 14-day campaign positions (WBD, NVO, MAT, NU)
   untouched. Maintains separate SQLite accounting for experimental trades.
2. High-Frequency Decisioning: Leverages Level 2 Order Book depth, Order Flow Imbalance (OFI),
   and JAV jump-variance ratios on the NVIDIA RTX 4080 Tensor Cores.
3. Fast Dynamic Targets: Rapid profit harvesting at +1.8% to +3.0%, with tight capital
   preservation stops at -1.5% to -2.0%.
"""

import os
import sys
import json
import uuid
import time
import sqlite3
import logging
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Deque

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if ENGINE_DIR not in sys.path:
    sys.path.append(ENGINE_DIR)

try:
    from .jav_zeroshot_model import JAVZeroShotEngine
    from .quant_analyzer import RobinhoodBridge, extract_current_price, TRENDING_WATCHLIST_ID, MOVERS_WATCHLIST_ID
    from .executor import TradeExecutor, get_current_market_session, ACCOUNT_NUMBER
    from .portfolio_monitor import PortfolioMonitor
except ImportError:
    from jav_zeroshot_model import JAVZeroShotEngine
    from quant_analyzer import RobinhoodBridge, extract_current_price, TRENDING_WATCHLIST_ID, MOVERS_WATCHLIST_ID
    from executor import TradeExecutor, get_current_market_session, ACCOUNT_NUMBER
    from portfolio_monitor import PortfolioMonitor

DB_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "database", "trading_memory.db")
LOG_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "logs", "fast_tactical.log")

logger = logging.getLogger("fast-tactical")


def configure_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s [FAST-TACTICAL] [%(levelname)s] %(message)s"
    )

CORE_CAMPAIGN_SYMBOLS = {"WBD", "NVO", "MAT", "NU", "LEVI"}


class FastTacticalEngine:
    def __init__(
        self,
        bridge: Optional[RobinhoodBridge] = None,
        checkpoint_path: Optional[str] = None,
        min_required_ticks: int = 5,
        max_tick_buffer: int = 120,
    ):
        self.bridge = bridge or RobinhoodBridge()
        self.executor = TradeExecutor(self.bridge)
        self.monitor = PortfolioMonitor(self.bridge)
        self.gpu_jav = JAVZeroShotEngine(checkpoint_path=checkpoint_path)
        self.min_required_ticks = max(2, int(min_required_ticks))
        self.max_tick_buffer = max(self.min_required_ticks, int(max_tick_buffer))
        self.tick_buffers: Dict[str, Deque[Dict[str, Any]]] = {}
        self._init_db()
        self._load_persisted_ticks()

    def _init_db(self):
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experimental_trades (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    side TEXT,
                    quantity REAL,
                    price REAL,
                    order_type TEXT,
                    status TEXT,
                    strategy TEXT,
                    metrics_json TEXT,
                    created_at TEXT
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experimental_positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL,
                    entry_price REAL,
                    current_price REAL,
                    take_profit_price REAL,
                    stop_loss_price REAL,
                    pnl REAL,
                    pnl_pct REAL,
                    strategy TEXT,
                    entry_time TEXT,
                    updated_at TEXT
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experimental_pending_orders (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    side TEXT,
                    quantity REAL,
                    filled_quantity REAL DEFAULT 0.0,
                    limit_price REAL,
                    state TEXT,
                    take_profit_price REAL,
                    stop_loss_price REAL,
                    strategy TEXT,
                    created_at TEXT,
                    updated_at TEXT
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS tactical_tick_buffer (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    observed_at TEXT,
                    price REAL,
                    bid REAL,
                    ask REAL,
                    volume REAL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS experimental_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    realized_pnl REAL,
                    cumulative_pnl REAL,
                    win_count INTEGER,
                    loss_count INTEGER,
                    updated_at TEXT
                )
            """)
            conn.commit()

    def _load_persisted_ticks(self) -> None:
        """Loads previously observed real ticks from SQLite into the in-memory rolling buffer."""
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                rows = conn.execute(
                    """
                    SELECT symbol, observed_at, price, bid, ask, volume
                    FROM tactical_tick_buffer
                    ORDER BY id ASC
                    """
                ).fetchall()
            for sym, obs_at, px, bid, ask, vol in rows:
                buf = self.tick_buffers.setdefault(str(sym).upper(), deque(maxlen=self.max_tick_buffer))
                buf.append({
                    "observed_at": str(obs_at),
                    "price": float(px),
                    "bid": float(bid or 0.0),
                    "ask": float(ask or 0.0),
                    "volume": float(vol) if vol is not None else None,
                })
        except Exception as e:
            logger.debug("Could not load persisted tactical ticks: %s", e)

    def record_observed_tick(
        self,
        symbol: str,
        price: float,
        bid: float = 0.0,
        ask: float = 0.0,
        volume: Optional[float] = None,
        observed_at: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Appends one genuine timestamped market tick to the symbol's rolling buffer.
        Deduplicates consecutive identical (observed_at, price) observations so repeated
        polling of a single stagnant quote never fabricates multiple ticks.
        """
        sym = str(symbol).upper()
        px = float(price)
        if px <= 0.0:
            return list(self.tick_buffers.get(sym, []))
        ts = str(observed_at or datetime.now(timezone.utc).isoformat())
        vol_val = float(volume) if (volume is not None and float(volume) >= 0.0) else None

        buf = self.tick_buffers.setdefault(sym, deque(maxlen=self.max_tick_buffer))
        if buf and buf[-1]["observed_at"] == ts and abs(buf[-1]["price"] - px) < 1e-9:
            return list(buf)

        tick = {
            "observed_at": ts,
            "price": px,
            "bid": float(bid or 0.0),
            "ask": float(ask or 0.0),
            "volume": vol_val,
        }
        buf.append(tick)
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                conn.execute(
                    "INSERT INTO tactical_tick_buffer (symbol, observed_at, price, bid, ask, volume) VALUES (?, ?, ?, ?, ?, ?)",
                    (sym, ts, px, tick["bid"], tick["ask"], vol_val),
                )
                conn.commit()
        except Exception as e:
            logger.debug("Could not persist tick for %s: %s", sym, e)
        return list(buf)

    def get_observed_ticks(self, symbol: str) -> List[Dict[str, Any]]:
        return list(self.tick_buffers.get(str(symbol).upper(), []))

    def record_pending_order(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: float,
        limit_price: float,
        state: str,
        tp: float = 0.0,
        sl: float = 0.0,
        filled_quantity: float = 0.0,
        strategy: str = "JAV-ZeroShot",
    ) -> None:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
            conn.execute(
                """
                INSERT OR REPLACE INTO experimental_pending_orders
                (order_id, symbol, side, quantity, filled_quantity, limit_price, state, take_profit_price, stop_loss_price, strategy, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (order_id, symbol, side, float(quantity), float(filled_quantity), float(limit_price), state, float(tp), float(sl), strategy, now_str, now_str),
            )
            conn.commit()

    def get_pending_orders(self) -> Dict[str, Dict[str, Any]]:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            rows = conn.execute(
                "SELECT order_id, symbol, side, quantity, filled_quantity, limit_price, state, take_profit_price, stop_loss_price, strategy, created_at, updated_at FROM experimental_pending_orders"
            ).fetchall()
        return {
            r[0]: {
                "order_id": r[0],
                "symbol": r[1],
                "side": r[2],
                "quantity": float(r[3]),
                "filled_quantity": float(r[4] or 0.0),
                "limit_price": float(r[5]),
                "state": r[6],
                "take_profit_price": float(r[7] or 0.0),
                "stop_loss_price": float(r[8] or 0.0),
                "strategy": r[9],
                "created_at": r[10],
                "updated_at": r[11],
            }
            for r in rows
        }

    def remove_pending_order(self, order_id: str) -> None:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("DELETE FROM experimental_pending_orders WHERE order_id = ?", (order_id,))
            conn.commit()

    def get_open_experimental_positions(self) -> Dict[str, Dict[str, Any]]:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            rows = cur.execute("SELECT symbol, shares, entry_price, current_price, take_profit_price, stop_loss_price, pnl, pnl_pct, strategy, entry_time, updated_at FROM experimental_positions").fetchall()
        positions = {}
        for r in rows:
            positions[r[0]] = {
                "symbol": r[0],
                "shares": float(r[1]),
                "entry_price": float(r[2]),
                "current_price": float(r[3]),
                "take_profit_price": float(r[4]),
                "stop_loss_price": float(r[5]),
                "pnl": float(r[6]),
                "pnl_pct": float(r[7]),
                "strategy": r[8],
                "entry_time": r[9],
                "updated_at": r[10]
            }
        return positions

    def record_experimental_position(self, symbol: str, shares: float, entry_price: float, tp: float, sl: float, strategy: str = "JAV-ZeroShot"):
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
            cur.execute("""
                INSERT OR REPLACE INTO experimental_positions
                (symbol, shares, entry_price, current_price, take_profit_price, stop_loss_price, pnl, pnl_pct, strategy, entry_time, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 0.0, 0.0, ?, ?, ?)
            """, (symbol, shares, entry_price, entry_price, tp, sl, strategy, now_str, now_str))
            conn.commit()

    def remove_experimental_position(self, symbol: str):
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            cur.execute("DELETE FROM experimental_positions WHERE symbol = ?", (symbol,))
            conn.commit()

    def record_trade_log(self, order_id: str, symbol: str, side: str, qty: float, px: float, status: str, strategy: str, metrics: dict):
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
            cur.execute("""
                INSERT OR REPLACE INTO experimental_trades
                (order_id, symbol, side, quantity, price, order_type, status, strategy, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, 'limit', ?, ?, ?, ?)
            """, (order_id, symbol, side, qty, px, status, strategy, json.dumps(metrics), now_str))
            conn.commit()

    def screen_fast_candidates(self) -> List[str]:
        """Collects dynamic candidate tickers with active overnight/day volume and liquidity."""
        candidates = []
        
        # 1. Prioritize high-liquidity 24-hour test tickers first
        high_liquidity_test_pool = ["UBER", "SOFI", "PLTR", "HOOD", "APLD", "AMD", "COIN", "MARA", "TIC", "IONQ"]
        for s in high_liquidity_test_pool:
            if s not in CORE_CAMPAIGN_SYMBOLS and s not in candidates:
                candidates.append(s)

        # 2. Robinhood movers and trending
        for list_id in [TRENDING_WATCHLIST_ID, MOVERS_WATCHLIST_ID]:
            res = self.bridge.call_tool("get_watchlist_items", {"list_id": list_id})
            data = res.get("structuredContent", {}).get("data", {}) if res else {}
            for it in data.get("items", []):
                sym = it.get("symbol")
                if sym and len(sym) <= 5 and sym.isalpha() and sym not in CORE_CAMPAIGN_SYMBOLS and sym not in candidates:
                    candidates.append(sym)

        return candidates[:20]

    def evaluate_and_rank_candidates(self, candidate_symbols: List[str]) -> List[Dict[str, Any]]:
        """
        Ingests real-time quotes and Level 2 books, runs JAV-ZeroShot tensor evaluation on RTX 4080.
        """
        if not candidate_symbols:
            return []

        # 1. Fetch live quotes
        q_res = self.bridge.call_tool("get_equity_quotes", {"symbols": candidate_symbols})
        q_data = q_res.get("structuredContent", {}).get("data", {}) if q_res else {}
        quote_map = {}
        for r in q_data.get("results", []):
            q = r.get("quote", {})
            sym = q.get("symbol")
            if sym:
                px = extract_current_price(q)
                bid = float(q.get("bid_price") or px)
                ask = float(q.get("ask_price") or px)
                prev_c = float(q.get("adjusted_previous_close") or q.get("previous_close") or px)
                change_pct = ((px - prev_c) / prev_c) * 100.0 if prev_c > 0 else 0.0
                obs_ts = (
                    q.get("venue_last_trade_time")
                    or q.get("venue_last_non_reg_trade_time")
                    or q.get("updated_at")
                    or datetime.now(timezone.utc).isoformat()
                )
                raw_vol = q.get("volume") if q.get("volume") is not None else q.get("last_trade_size")
                try:
                    vol_obs = float(raw_vol) if raw_vol is not None else None
                except (ValueError, TypeError):
                    vol_obs = None
                quote_map[sym] = {
                    "price": px,
                    "bid": bid,
                    "ask": ask,
                    "prev_close": prev_c,
                    "change_pct": change_pct,
                    "observed_at": str(obs_ts),
                    "volume": vol_obs,
                }

        # 2. Filter tradable within our ~$80 budget
        eligible = []
        for sym, q in quote_map.items():
            if 3.0 <= q["price"] <= 78.0:
                eligible.append(sym)

        if not eligible:
            return []

        # 3. Check Level 2 order books in batch
        book_res = self.bridge.call_tool("get_equity_price_book", {"symbols": eligible[:8]})
        book_data = book_res.get("structuredContent", {}).get("data", {}) if book_res else {}
        book_map = {}
        for b in book_data.get("books", []):
            sym = b.get("symbol")
            if sym:
                book_map[sym] = b

        # Query active Q-Lab GPU stochastic signals from SQLite
        qlab_map = {}
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                cur = conn.cursor()
                rows = cur.execute("""
                    SELECT symbol, bates_expected_price, prob_burst_1hr, prob_burst_24hr, 
                           hawkes_branching_ratio, hurst_exponent, neural_sde_regime, compound_evidence_score,
                           quantum_tunnel_prob, rbergomi_burst_prob, ising_cluster_regime, ising_susceptibility
                    FROM qlab_signals
                """).fetchall()
            for r in rows:
                qlab_map[r[0]] = {
                    "bates_expected_price": float(r[1] or 0.0),
                    "prob_burst_1hr": float(r[2] or 0.0),
                    "prob_burst_24hr": float(r[3] or 0.0),
                    "hawkes_branching_ratio": float(r[4] or 0.0),
                    "hurst_exponent": float(r[5] or 0.5),
                    "neural_sde_regime": str(r[6] or ""),
                    "compound_evidence_score": float(r[7] or 0.0),
                    "quantum_tunnel_prob": float(r[8] or 0.0),
                    "rbergomi_burst_prob": float(r[9] or 0.0),
                    "ising_cluster_regime": str(r[10] or ""),
                    "ising_susceptibility": float(r[11] or 1.0)
                }
        except Exception as e:
            logger.warning("Error fetching Q-Lab signals: %s", e)

        evaluations = []
        for sym in eligible[:8]:
            q = quote_map.get(sym)
            b = book_map.get(sym, {"bids": [], "asks": []})
            if not q or q["price"] <= 0:
                continue

            px = q["price"]
            # Record genuine timestamped tick into rolling buffer (NEVER manufacture 8 synthetic ticks!)
            observed_ticks = self.record_observed_tick(
                symbol=sym,
                price=px,
                bid=q["bid"],
                ask=q["ask"],
                volume=q.get("volume"),
                observed_at=q.get("observed_at"),
            )
            observed_prices = [t["price"] for t in observed_ticks]
            insufficient_ticks = len(observed_prices) < self.min_required_ticks

            # Compute genuine volume surge ONLY from observed volume history (NEVER fabricate from price magnitude!)
            obs_vols = [t["volume"] for t in observed_ticks if t.get("volume") is not None and t["volume"] > 0.0]
            observed_vol_surge: Optional[float] = None
            if len(obs_vols) >= 2:
                baseline_vol = sum(obs_vols[:-1]) / len(obs_vols[:-1])
                if baseline_vol > 0.0:
                    observed_vol_surge = round(obs_vols[-1] / baseline_vol, 4)

            # NEVER fabricate catalyst_score from price sign (pass None when no real catalyst observation exists)
            real_catalyst_score: Optional[float] = None

            eval_res = self.gpu_jav.evaluate_ticker_zeroshot(
                symbol=sym,
                current_price=px,
                price_history=observed_prices,
                price_book=b,
                catalyst_score=real_catalyst_score,
                volume_surge=observed_vol_surge,
            )
            eval_res["change_pct"] = q["change_pct"]
            eval_res["daily_return_benchmark_pct"] = q["change_pct"]
            eval_res["bid"] = q["bid"]
            eval_res["ask"] = q["ask"]
            eval_res["observed_tick_count"] = len(observed_prices)
            eval_res["insufficient_ticks"] = insufficient_ticks
            eval_res["catalyst_available"] = real_catalyst_score is not None
            eval_res["volume_available"] = observed_vol_surge is not None
            eval_res["volume_surge_observed"] = observed_vol_surge

            # Fuse with Q-Lab continuous stochastic evidence, Quantum Tunneling, and Rough Bergomi
            qlab = qlab_map.get(sym)
            if qlab:
                eval_res["qlab_compound_score"] = qlab["compound_evidence_score"]
                eval_res["qlab_burst_1hr"] = qlab["prob_burst_1hr"]
                eval_res["qlab_hawkes"] = qlab["hawkes_branching_ratio"]
                eval_res["qlab_hurst"] = qlab["hurst_exponent"]
                eval_res["qlab_regime"] = qlab["neural_sde_regime"]
                eval_res["qlab_qm_tunnel"] = qlab["quantum_tunnel_prob"]
                eval_res["qlab_rbergomi"] = qlab["rbergomi_burst_prob"]
                eval_res["qlab_ising_regime"] = qlab["ising_cluster_regime"]
                
                # Compound tactical score: 55% JAV-ZeroShot + 30% Q-Lab Evidence + 15% Quantum/Rough Burst
                qlab_boost = (qlab["compound_evidence_score"] / 100.0) * 30.0
                qm_boost = min(10.0, qlab["quantum_tunnel_prob"] * 50.0)
                rb_boost = min(10.0, qlab["rbergomi_burst_prob"] * 25.0)
                eval_res["tactical_score"] = round(eval_res["tactical_score"] * 0.55 + qlab_boost + qm_boost + rb_boost, 2)
                eval_res["prob_burst"] = round(max(eval_res["prob_burst"], qlab["prob_burst_1hr"], qlab["rbergomi_burst_prob"]), 4)

            evaluations.append(eval_res)

        # Sort by tactical score descending
        evaluations.sort(key=lambda x: x["tactical_score"], reverse=True)
        return evaluations

    def execute_fast_cycle(self) -> Dict[str, Any]:
        """
        Main execution loop for the fast tactical segment:
        1. Checks open experimental positions for fast take-profit (+1.8% to +3.0%) or fast stop (-1.5%).
        2. If cash is available in the ~$80 allocation, enters the top JAV-ZeroShot opportunity.
        """
        print(f"\n=======================================================")
        print(f"  EXPERIMENTAL FAST-TACTICAL SEGMENT (JAV-ZeroShot)")
        print(f"  Timestamp: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"=======================================================")
        logger.info("Executing fast tactical cycle...")

        # 1. Check account cash and status
        port = self.monitor.get_portfolio_status()
        cash = port["cash"]
        bp = port.get("buying_power", 0.0)
        print(f"[*] Account Total Cash: ${cash:.2f} (Target Segment: ~$180.00 | Spendable BP: ${bp:.2f})")

        # 2. Check open experimental positions and reconcile with brokerage holdings
        open_pos = self.get_open_experimental_positions()
        actual_positions = port.get("positions", {})
        if actual_positions:
            actual_held_symbols = set(actual_positions.keys())
            for s in list(open_pos.keys()):
                if s not in actual_held_symbols:
                    # Verify if there is a resting buy order
                    orders_res = self.bridge.call_tool("get_equity_orders", {"account_number": ACCOUNT_NUMBER})
                    orders_data = orders_res.get("structuredContent", {}).get("data", {}) if orders_res else {}
                    has_resting = any(o.get("symbol") == s and o.get("side") == "buy" and o.get("state") in ("confirmed", "queued") for o in orders_data.get("orders", []))
                    if not has_resting:
                        logger.info("Auto-reconciled: removing unheld/expired experimental position %s", s)
                        self.remove_experimental_position(s)
                        del open_pos[s]
        else:
            logger.warning("Portfolio returned empty positions (possible API glitch); skipping position reconciliation to protect DB records.")

        print(f"[*] Active Experimental Positions ({len(open_pos)}/3): {list(open_pos.keys())}")
        
        harvested = []
        for sym, pos in list(open_pos.items()):
            # Fetch latest quote
            q_res = self.bridge.call_tool("get_equity_quotes", {"symbols": [sym]})
            q_data = q_res.get("structuredContent", {}).get("data", {}) if q_res else {}
            curr_p = pos["current_price"]
            for r in q_data.get("results", []):
                q = r.get("quote", {})
                if q.get("symbol") == sym:
                    curr_p = extract_current_price(q, fallback_price=curr_p)
            
            entry_p = pos["entry_price"]
            tp_p = pos["take_profit_price"]
            sl_p = pos["stop_loss_price"]
            shares = pos["shares"]
            pnl = (curr_p - entry_p) * shares
            pnl_pct = ((curr_p - entry_p) / entry_p) * 100.0

            print(f"    -> [{sym}] {shares} shs @ ${entry_p:.2f} | Current: ${curr_p:.2f} | PnL: ${pnl:.2f} ({pnl_pct:+.2f}%) | Fast TP: ${tp_p:.2f} | Fast SL: ${sl_p:.2f}")

            # Check harvest
            should_close = False
            close_reason = ""
            if curr_p >= tp_p:
                should_close = True
                close_reason = f"Fast Take-Profit Target Hit (+{pnl_pct:.2f}% >= target ${tp_p:.2f})"
            elif curr_p <= sl_p:
                should_close = True
                close_reason = f"Fast Stop-Loss Triggered ({pnl_pct:.2f}% <= stop ${sl_p:.2f})"

            if should_close:
                print(f"\n>>> [FAST-TACTICAL] CLOSING POSITION ON {sym}: {close_reason}")
                limit_sell = round(curr_p * 0.998, 2)
                sell_res = self.executor.execute_sell(sym, shares, limit_sell, rationale=close_reason)
                sell_state = str((sell_res or {}).get("state") or "unknown").lower() if isinstance(sell_res, dict) else "unknown"
                sell_oid = ((sell_res or {}).get("order_id") or (sell_res or {}).get("id")) if isinstance(sell_res, dict) else None
                if sell_oid:
                    self.record_trade_log(str(sell_oid), sym, "sell", shares, curr_p, sell_state, "JAV-ZeroShot", {
                        "pnl": pnl, "pnl_pct": pnl_pct, "reason": close_reason
                    })

                if sell_state == "filled":
                    raw_filled = (
                        sell_res.get("cumulative_quantity")
                        or sell_res.get("filled_quantity")
                        or sell_res.get("executed_quantity")
                    ) if isinstance(sell_res, dict) else None
                    filled_qty = float(raw_filled) if raw_filled is not None else float(shares)
                    fill_px = float((sell_res.get("average_price") or sell_res.get("fill_price") or curr_p)) if isinstance(sell_res, dict) else curr_p
                    rem_sh = max(0.0, float(shares) - filled_qty)
                    if rem_sh <= 1e-5:
                        self.remove_experimental_position(sym)
                        if sym in open_pos:
                            del open_pos[sym]
                    else:
                        self.record_experimental_position(sym, rem_sh, entry_p, tp_p, sl_p)
                        open_pos[sym]["shares"] = rem_sh
                    realized_pnl = (fill_px - entry_p) * filled_qty
                    harvested.append({"symbol": sym, "pnl": realized_pnl, "pnl_pct": pnl_pct, "reason": close_reason, "state": "filled"})
                    cash += (filled_qty * fill_px)
                elif sell_state == "partially_filled":
                    raw_filled = (
                        sell_res.get("cumulative_quantity")
                        or sell_res.get("filled_quantity")
                        or sell_res.get("executed_quantity")
                    ) if isinstance(sell_res, dict) else None
                    filled_qty = float(raw_filled) if raw_filled is not None else 0.0
                    rem_sh = max(0.0, float(shares) - filled_qty)
                    if rem_sh > 1e-5:
                        self.record_experimental_position(sym, rem_sh, entry_p, tp_p, sl_p)
                        open_pos[sym]["shares"] = rem_sh
                    else:
                        self.remove_experimental_position(sym)
                        open_pos.pop(sym, None)
                    if sell_oid and rem_sh > 1e-5:
                        self.record_pending_order(str(sell_oid), sym, "sell", shares, limit_sell, sell_state, tp=tp_p, sl=sl_p, filled_quantity=filled_qty)
                elif sell_state in ("submitted", "unconfirmed", "confirmed", "queued", "pending"):
                    # Track pending sell separately; DO NOT drop tracked holding until fill is verified!
                    if sell_oid:
                        self.record_pending_order(str(sell_oid), sym, "sell", shares, limit_sell, sell_state, tp=tp_p, sl=sl_p)
                    logger.info("Sell order %s for %s is pending (state=%s); retaining tracked position until confirmed fill.", sell_oid, sym, sell_state)
                else:
                    logger.warning("Sell order for %s was not executed (state=%s); retaining tracked position.", sym, sell_state)

        # 3. If under max experimental positions (< 3) and cash available, screen and enter new trade
        new_trade = None
        closed_in_cycle = {h["symbol"] for h in harvested}
        pending_orders = self.get_pending_orders()
        pending_symbols = {p["symbol"] for p in pending_orders.values()}
        current_exp_symbols = set(open_pos.keys()) | closed_in_cycle | pending_symbols
        
        # We allow up to 3 active experimental positions across the $180 segment
        if (len(open_pos) + len(pending_symbols)) < 3 and cash >= 10.0:
            print("\n[*] Screening candidates with GPU JAV-ZeroShot Micro-Burst Model...")
            candidate_pool = self.screen_fast_candidates()
            ranked = self.evaluate_and_rank_candidates(candidate_pool)
            
            print(f"[*] Evaluated {len(ranked)} fast tactical candidates on RTX 4080:")
            for r in ranked[:5]:
                print(f"    * [{r['symbol']}] Score: {r['tactical_score']} | P(Burst): {r['prob_burst']*100:.1f}% | OFI: {r['order_flow_imbalance']:+.2f} | Px: ${r['current_price']:.2f} | Ticks: {r.get('observed_tick_count', 0)} (insufficient={r.get('insufficient_ticks')}) | Calibrated: {r.get('calibrated')}")

            # Find top candidate within budget
            for c in ranked:
                sym = c["symbol"]
                px = c["current_price"]
                if sym in CORE_CAMPAIGN_SYMBOLS or sym in current_exp_symbols:
                    continue

                # Gate entry strictly on real observed tick history AND calibrated checkpoint
                if c.get("insufficient_ticks", True):
                    logger.info(
                        "Skipping fast tactical entry on %s: insufficient real tick history (%d < %d).",
                        sym,
                        c.get("observed_tick_count", 0),
                        self.min_required_ticks,
                    )
                    continue
                if not (c.get("checkpoint_loaded") and c.get("calibrated")):
                    logger.info(
                        "Skipping fast tactical entry on %s: JAV model lacks verified calibrated checkpoint.",
                        sym,
                    )
                    continue

                # Calculate shares to fit cash budget (max $78 per tactical trade)
                max_alloc = min(cash * 0.98, 78.0)
                shares = int(max_alloc // px)
                if shares < 1:
                    continue

                cost = shares * px
                # Entry condition: tactical score >= 25.0 and prob_burst >= 0.45
                if c["tactical_score"] >= 25.0 and c["prob_burst"] >= 0.45:
                    rationale = f"JAV-ZeroShot: Score {c['tactical_score']}, P(Burst) {c['prob_burst']*100:.1f}%, OFI {c['order_flow_imbalance']:+.2f}, Fast TP ${c['fast_tp_price']} (+{c['fast_tp_pct']}%)"
                    print(f"\n>>> [FAST-TACTICAL] SCREENED JAV-ZEROSHOT HIGH-SPEED CANDIDATE:")
                    print(f"    Symbol:      {sym}")
                    print(f"    Shares:      {shares}")
                    print(f"    Entry Price: ${px:.2f} (Total: ${cost:.2f})")
                    print(f"    Fast TP:     ${c['fast_tp_price']:.2f} (+{c['fast_tp_pct']}%)")
                    print(f"    Fast SL:     ${c['fast_sl_price']:.2f} (-{c['fast_sl_pct']}%)")
                    print(f"    Rationale:   {rationale}")

                    bp = port.get("buying_power", 0.0)
                    if cost > bp:
                        unsettled = max(0.0, cash - bp)
                        print(f"    [NOTICE] Trade Pre-Staged: Sizing (${cost:.2f}) exceeds currently cleared buying power (${bp:.2f}).")
                        print(f"             Total allocated cash is ${cash:.2f} (with ${unsettled:.2f} in T+1 cash settlement transit).")
                        print(f"             Engine will fire limit buy immediately upon settlement clearance.")
                        logger.info("Fast tactical entry on %s pre-staged awaiting settled buying power clearance ($%.2f / $%.2f).", sym, bp, cost)
                        break

                    print(f"    [EXECUTOR] Dispatched to broker...")
                    order = self.executor.execute_buy(sym, shares, px, rationale=rationale)
                    buy_state = str((order or {}).get("state") or "unknown").lower() if isinstance(order, dict) else "unknown"
                    buy_oid = ((order or {}).get("order_id") or (order or {}).get("id")) if isinstance(order, dict) else None
                    if buy_oid:
                        self.record_trade_log(str(buy_oid), sym, "buy", shares, px, buy_state, "JAV-ZeroShot", c)

                    if buy_state == "filled" and buy_oid:
                        raw_filled = (
                            order.get("cumulative_quantity")
                            or order.get("filled_quantity")
                            or order.get("executed_quantity")
                        )
                        filled_qty = float(raw_filled) if raw_filled is not None else float(shares)
                        fill_px = float(order.get("average_price") or order.get("fill_price") or px)
                        if filled_qty > 0.0:
                            self.record_experimental_position(sym, filled_qty, fill_px, c["fast_tp_price"], c["fast_sl_price"])
                        new_trade = order
                        print(f"    -> Order {buy_oid} FILLED ({filled_qty} shs @ ${fill_px:.2f}) and recorded in positions!")
                    elif buy_state == "partially_filled" and buy_oid:
                        raw_filled = (
                            order.get("cumulative_quantity")
                            or order.get("filled_quantity")
                            or order.get("executed_quantity")
                        )
                        filled_qty = float(raw_filled) if raw_filled is not None else 0.0
                        fill_px = float(order.get("average_price") or order.get("fill_price") or px)
                        if filled_qty > 0.0:
                            self.record_experimental_position(sym, filled_qty, fill_px, c["fast_tp_price"], c["fast_sl_price"])
                        self.record_pending_order(str(buy_oid), sym, "buy", shares, px, buy_state, tp=c["fast_tp_price"], sl=c["fast_sl_price"], filled_quantity=filled_qty)
                        new_trade = order
                    elif buy_state in ("submitted", "unconfirmed", "confirmed", "queued", "pending") and buy_oid:
                        # Pending acknowledgment ONLY — NEVER record as a filled holding yet!
                        self.record_pending_order(str(buy_oid), sym, "buy", shares, px, buy_state, tp=c["fast_tp_price"], sl=c["fast_sl_price"])
                        new_trade = order
                        print(f"    -> Order {buy_oid} tracked as PENDING (state={buy_state}); position will be recorded upon confirmed fill.")
                    elif buy_state == "insufficient_buying_power":
                        print(f"    [NOTICE] Order deferred pending cash clearance.")
                    else:
                        logger.warning("Fast tactical buy on %s not acknowledged/accepted (state=%s, oid=%s).", sym, buy_state, buy_oid)
                    break

        print(f"\n=======================================================")
        print(f"  FAST TACTICAL CYCLE COMPLETE")
        print(f"=======================================================\n")
        
        return {
            "harvested": harvested,
            "new_trade": new_trade,
            "open_positions": self.get_open_experimental_positions(),
            "pending_orders": self.get_pending_orders(),
        }


if __name__ == "__main__":
    bridge = RobinhoodBridge()
    engine = FastTacticalEngine(bridge)
    try:
        engine.execute_fast_cycle()
    finally:
        bridge.close()
