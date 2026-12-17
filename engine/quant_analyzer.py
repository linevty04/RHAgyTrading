import os
import re
import sys
import json
import time
import queue
import sqlite3
import threading
import subprocess
import numpy as np
import logging
from contextlib import closing
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if ENGINE_DIR not in sys.path:
    sys.path.append(ENGINE_DIR)

try:
    from .gpu_quant_engine import GPUQuantEngine
except ImportError:
    from gpu_quant_engine import GPUQuantEngine

DB_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "database", "trading_memory.db")
logger = logging.getLogger("quant-analyzer")
MCP_SERVER_PATH = os.path.join(os.path.dirname(ENGINE_DIR), "robinhood_mcp_server.py")

TRENDING_WATCHLIST_ID = "ea06e8e3-e435-4d19-9b51-33f8930d8cb4"
MOVERS_WATCHLIST_ID = "eddbebe5-34cc-4df1-953c-d3e3cb55bc19"
EARNINGS_WATCHLIST_ID = "a18cdf8c-46c3-4585-be8f-d2cd57ec8bb1"


def _parse_quote_ts(ts_raw: str) -> Optional[datetime]:
    s = str(ts_raw or "").strip()
    if not s:
        return None
    try:
        norm = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), s)
        if norm.endswith(("Z", "z")):
            norm = norm[:-1] + "+00:00"
        norm = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", norm)
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def extract_current_price(q: dict, fallback_price: float = 0.0) -> float:
    """Selects the latest trade price by comparing parsed UTC timestamps of regular vs non-regular sessions."""
    p_reg = float(q.get("last_trade_price") or 0.0)
    t_reg = str(q.get("venue_last_trade_time") or "")
    p_non = float(q.get("last_non_reg_trade_price") or 0.0)
    t_non = str(q.get("venue_last_non_reg_trade_time") or "")

    if p_reg > 0 and p_non > 0:
        dt_reg = _parse_quote_ts(t_reg)
        dt_non = _parse_quote_ts(t_non)
        if dt_non is not None and dt_reg is not None:
            return p_non if dt_non > dt_reg else p_reg
        if dt_non is not None and dt_reg is None:
            return p_non
        if dt_reg is not None and dt_non is None:
            return p_reg
        return p_non if t_non > t_reg else p_reg
    elif p_non > 0:
        return p_non
    elif p_reg > 0:
        return p_reg
    return fallback_price

class RobinhoodBridge:
    def __init__(self, rpc_timeout: float = 15.0):
        self.proc = None
        self.err_file = None
        self.req_id = 0
        self.rpc_timeout = float(rpc_timeout)
        self._stdout_queue: Optional["queue.Queue[Optional[str]]"] = None
        self._stdout_queue_proc = None
        self._stdout_reader_thread: Optional[threading.Thread] = None
        self._rpc_lock = threading.Lock()
        self.last_rpc_error: Optional[Dict[str, Any]] = None
        self._start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _ensure_stdout_reader(self) -> "queue.Queue[Optional[str]]":
        proc = self.proc
        if proc is None or proc.stdout is None:
            raise RuntimeError("MCP subprocess stdout is unavailable")
        if getattr(self, "_stdout_queue_proc", None) is proc and getattr(self, "_stdout_queue", None) is not None:
            return self._stdout_queue

        line_q: "queue.Queue[Optional[str]]" = queue.Queue()
        stdout_pipe = proc.stdout

        def _reader_loop() -> None:
            try:
                while True:
                    line = stdout_pipe.readline()
                    if not line:
                        line_q.put(None)
                        break
                    line_q.put(line)
            except Exception:
                line_q.put(None)

        t = threading.Thread(target=_reader_loop, name="quant-analyzer-mcp-stdout-reader", daemon=True)
        t.start()
        self._stdout_queue = line_q
        self._stdout_queue_proc = proc
        self._stdout_reader_thread = t
        return line_q

    def _start(self):
        py_exe = sys.executable or "python"
        self.err_log_path = os.path.join(os.path.dirname(ENGINE_DIR), "logs", "mcp_server.log")
        os.makedirs(os.path.dirname(self.err_log_path), exist_ok=True)
        self.err_file = open(self.err_log_path, "a", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(
                [py_exe, "-u", MCP_SERVER_PATH],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.err_file,
                text=True
            )
            self._ensure_stdout_reader()
            # Initialize
            init_res = self.call_rpc("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "quant-analyzer", "version": "1.0"}
            })
            if not init_res or "error" in init_res:
                raise TimeoutError(f"MCP initialize failed: {init_res}")
            self.send_notification("notifications/initialized")
        except Exception:
            self.close()
            raise

    def call_rpc(self, method, params=None, timeout: Optional[float] = None):
        eff_timeout = max(0.01, float(timeout if timeout is not None else getattr(self, "rpc_timeout", 15.0)))
        rpc_lock = getattr(self, "_rpc_lock", None)
        if rpc_lock is None:
            rpc_lock = threading.Lock()
            self._rpc_lock = rpc_lock

        with rpc_lock:
            if not self.proc or self.proc.poll() is not None:
                err = {"code": -32001, "message": "MCP subprocess is not active", "state": "unknown", "timeout": False}
                self.last_rpc_error = err
                return {"jsonrpc": "2.0", "id": None, "error": err, "state": "unknown", "timeout": False}

            line_q = self._ensure_stdout_reader()
            self.req_id += 1
            req_id = self.req_id
            req = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {}
            }
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()

            deadline = time.monotonic() + eff_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    err = {
                        "code": -32000,
                        "message": f"RPC timeout waiting for '{method}' response after {eff_timeout:.2f}s",
                        "state": "unknown",
                        "timeout": True,
                    }
                    self.last_rpc_error = err
                    logger.warning("RobinhoodBridge RPC timeout on %s after %.2fs", method, eff_timeout)
                    return {"jsonrpc": "2.0", "id": req_id, "error": err, "state": "unknown", "timeout": True}
                try:
                    line = line_q.get(timeout=remaining)
                except queue.Empty:
                    err = {
                        "code": -32000,
                        "message": f"RPC timeout waiting for '{method}' response after {eff_timeout:.2f}s",
                        "state": "unknown",
                        "timeout": True,
                    }
                    self.last_rpc_error = err
                    logger.warning("RobinhoodBridge RPC timeout on %s after %.2fs", method, eff_timeout)
                    return {"jsonrpc": "2.0", "id": req_id, "error": err, "state": "unknown", "timeout": True}

                if line is None:
                    err = {"code": -32002, "message": "MCP subprocess stdout EOF", "state": "unknown", "timeout": False}
                    self.last_rpc_error = err
                    return None
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and "id" in parsed and parsed.get("id") != req_id:
                    continue
                self.last_rpc_error = None
                return parsed

    def send_notification(self, method, params=None):
        req = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {}
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()

    def call_tool_with_status(self, name, args, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Calls an MCP tool and returns explicit state ('ok' | 'unknown' | 'error') and timeout flag."""
        res = self.call_rpc("tools/call", {"name": name, "arguments": args}, timeout=timeout)
        if not res:
            return {"ok": False, "result": None, "state": "unknown", "timeout": False, "error": "empty_response"}
        if "error" in res:
            err = res.get("error") or {}
            is_to = bool(res.get("timeout") or (isinstance(err, dict) and err.get("timeout")))
            return {
                "ok": False,
                "result": None,
                "state": "unknown" if is_to else str((err.get("state") if isinstance(err, dict) else None) or "error"),
                "timeout": is_to,
                "error": err,
            }
        return {"ok": True, "result": res.get("result", {}), "state": "ok", "timeout": False, "error": None}

    def call_tool(self, name, args, timeout: Optional[float] = None):
        res = self.call_rpc("tools/call", {"name": name, "arguments": args}, timeout=timeout)
        if not res or "error" in res:
            return None
        return res.get("result", {})

    def close(self):
        proc = getattr(self, "proc", None)
        reader_t = getattr(self, "_stdout_reader_thread", None)
        self.proc = None
        self._stdout_queue = None
        self._stdout_queue_proc = None
        self._stdout_reader_thread = None
        if proc is not None:
            stdin_stream = getattr(proc, "stdin", None)
            if stdin_stream is not None and not stdin_stream.closed:
                try:
                    stdin_stream.close()
                except Exception:
                    pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if reader_t is not None and reader_t.is_alive():
                reader_t.join(timeout=1.0)
            for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except Exception:
                        pass
        err_file = getattr(self, "err_file", None)
        self.err_file = None
        if err_file is not None and not err_file.closed:
            try:
                err_file.close()
            except Exception:
                pass


def fetch_live_market_watchlist_symbols(bridge: RobinhoodBridge) -> List[str]:
    """Fetches high-momentum symbols directly from Robinhood's Trending, Movers, and Earnings lists."""
    symbols = set()
    for list_id in [TRENDING_WATCHLIST_ID, MOVERS_WATCHLIST_ID, EARNINGS_WATCHLIST_ID]:
        res = bridge.call_tool("get_watchlist_items", {"list_id": list_id})
        data = {}
        if res and "structuredContent" in res:
            data = res["structuredContent"].get("data", {})
        elif res and "data" in res:
            data = res["data"]
        for it in data.get("items", []):
            if it.get("object_type") == "instrument":
                sym = it.get("symbol")
                if sym and len(sym) <= 5 and sym.isalpha():
                    symbols.add(sym)
    return list(symbols)


def fetch_earnings_calendar_catalysts(bridge: RobinhoodBridge) -> Dict[str, dict]:
    """Fetches high-market-cap earnings catalysts directly from Robinhood's earnings calendar."""
    earnings_catalysts = {}
    try:
        res = bridge.call_tool("get_earnings_calendar", {"days": 7, "filter": "high_market_cap"})
        data = {}
        if res and "structuredContent" in res and "data" in res["structuredContent"]:
            data = res["structuredContent"]["data"]
        elif res and "data" in res:
            data = res["data"]
        for r in data.get("results", []):
            sym = r.get("symbol")
            if sym and len(sym) <= 5 and sym.isalpha():
                rep = r.get("report", {})
                eps = r.get("eps", {})
                date_str = rep.get("date", "")
                timing = rep.get("timing", "")
                actual = eps.get("actual")
                est = eps.get("estimate")
                
                score = 3.5
                sentiment = 3.2
                if actual is not None and est is not None:
                    try:
                        if float(actual) > float(est):
                            score = 4.8
                            sentiment = 4.5
                    except Exception:
                        pass
                earnings_catalysts[sym] = {
                    "ticker": sym,
                    "sentiment": sentiment,
                    "catalyst_score": score,
                    "articles": [f"Robinhood Earnings Calendar: {date_str} ({timing}) | Est: {est} | Actual: {actual}"]
                }
    except Exception as e:
        logger.warning(f"Failed to fetch earnings calendar catalysts: {e}")
    return earnings_catalysts


def analyze_candidates(candidates, include_market_watchlists: bool = True):
    gpu_engine = GPUQuantEngine()

    candidate_tickers = {c["ticker"]: c for c in candidates}

    def get_data(res):
        if not res:
            return {}
        if "structuredContent" in res and "data" in res["structuredContent"]:
            return res["structuredContent"]["data"]
        return res.get("data", {})

    quote_map = {}
    fund_map = {}
    rating_map = {}
    trad_map = {}

    with RobinhoodBridge() as bridge:
        # Optionally merge Robinhood Trending & Mover symbols and Earnings Calendar
        if include_market_watchlists:
            rh_symbols = fetch_live_market_watchlist_symbols(bridge)
            for s in rh_symbols:
                if s not in candidate_tickers:
                    candidate_tickers[s] = {
                        "ticker": s,
                        "sentiment": 3.0,
                        "catalyst_score": 2.0,
                        "articles": ["Robinhood Live Trending / Mover Radar"]
                    }
            earnings_cats = fetch_earnings_calendar_catalysts(bridge)
            for s, cat_info in earnings_cats.items():
                if s not in candidate_tickers:
                    candidate_tickers[s] = cat_info
                else:
                    candidate_tickers[s]["catalyst_score"] = max(candidate_tickers[s].get("catalyst_score", 0.0), cat_info["catalyst_score"])
                    candidate_tickers[s]["sentiment"] = max(candidate_tickers[s].get("sentiment", 0.0), cat_info["sentiment"])
                    candidate_tickers[s]["articles"].extend(cat_info["articles"])

        all_symbols = list(candidate_tickers.keys())[:35]
        if not all_symbols:
            return []

        # 1. Fetch live quotes (batch up to 30)
        quotes_res = bridge.call_tool("get_equity_quotes", {"symbols": all_symbols})
        q_data = get_data(quotes_res)
        for r in q_data.get("results", []):
            q = r.get("quote", {})
            sym = q.get("symbol")
            if sym:
                last_p = extract_current_price(q, fallback_price=0.0)
                ask_p = float(q.get("ask_price") or last_p)
                bid_p = float(q.get("bid_price") or last_p)
                prev_c = float(q.get("adjusted_previous_close") or q.get("previous_close") or last_p)
                quote_map[sym] = {
                    "price": last_p,
                    "ask": ask_p,
                    "bid": bid_p,
                    "prev_close": prev_c,
                    "change_pct": round(((last_p - prev_c) / prev_c) * 100.0, 2) if prev_c > 0 else 0.0
                }

        # 2. Fetch fundamentals
        funds_res = bridge.call_tool("get_equity_fundamentals", {"symbols": all_symbols})
        f_data = get_data(funds_res)
        for f in f_data.get("results", []):
            sym = f.get("symbol")
            if sym:
                vol = float(f.get("volume") or 0.0)
                avg_vol = float(f.get("average_volume_30_days") or f.get("average_volume_2_weeks") or 1.0)
                vol_ratio = vol / avg_vol if avg_vol > 0 else 1.0
                pe = float(f.get("pe_ratio") or 0.0)
                high_52 = float(f.get("high_52_weeks") or 0.0)
                low_52 = float(f.get("low_52_weeks") or 0.0)
                fund_map[sym] = {
                    "volume": vol,
                    "avg_volume": avg_vol,
                    "vol_ratio": round(vol_ratio, 2),
                    "pe_ratio": pe,
                    "high_52": high_52,
                    "low_52": low_52
                }

        # 3. Fetch analyst ratings
        ratings_res = bridge.call_tool("get_equity_analyst_ratings", {"symbols": all_symbols})
        r_data = get_data(ratings_res)
        for r in r_data.get("results", []):
            sym = r.get("symbol")
            ratings = r.get("ratings") or {}
            if sym and ratings:
                buys = ratings.get("num_buy_ratings", 0)
                holds = ratings.get("num_hold_ratings", 0)
                sells = ratings.get("num_sell_ratings", 0)
                mean_t = float(ratings.get("mean_price_target") or 0.0)
                rating_map[sym] = {
                    "buys": buys,
                    "holds": holds,
                    "sells": sells,
                    "mean_target": mean_t
                }

        # 4. Fetch tradability (Account YOUR_RH_ACCOUNT_ID, split max 10 per call)
        for i in range(0, len(all_symbols), 10):
            chunk = all_symbols[i:i+10]
            trad_res = bridge.call_tool("get_equity_tradability", {"account_number": "YOUR_RH_ACCOUNT_ID", "symbols": chunk})
            t_data = get_data(trad_res)
            for t in t_data.get("results", []):
                sym = t.get("symbol")
                if sym:
                    trad_map[sym] = {
                        "tradeable": t.get("tradeable", False),
                        "all_day": t.get("all_day_tradability") == "tradable"
                    }

    # Query active Q-Lab GPU stochastic signals from SQLite
    qlab_map = {}
    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            rows = cur.execute("SELECT symbol, bates_expected_price, prob_burst_1hr, prob_burst_24hr, copula_tail_beta, hawkes_branching_ratio, hurst_exponent, neural_sde_regime, compound_evidence_score FROM qlab_signals").fetchall()
        for r in rows:
            qlab_map[r[0]] = {
                "bates_expected_price": float(r[1] or 0.0),
                "prob_burst_1hr": float(r[2] or 0.0),
                "prob_burst_24hr": float(r[3] or 0.0),
                "copula_tail_beta": float(r[4] or 1.0),
                "hawkes_branching_ratio": float(r[5] or 0.0),
                "hurst_exponent": float(r[6] or 0.5),
                "neural_sde_regime": str(r[7] or ""),
                "compound_evidence_score": float(r[8] or 0.0)
            }
    except Exception as e:
        logger.warning("Error fetching Q-Lab signals in quant_analyzer: %s", e)

    # Quantitative scoring & GPU Monte Carlo Simulation
    scored = []
    for sym, c in candidate_tickers.items():
        q = quote_map.get(sym)
        if not q or q["price"] < 1.0:
            continue
        if sym in trad_map and not (trad_map[sym]["tradeable"] and trad_map[sym]["all_day"]):
            continue

        f = fund_map.get(sym, {"vol_ratio": 1.0, "pe_ratio": 0.0, "high_52": 0.0, "low_52": 0.0})
        r = rating_map.get(sym, {"buys": 0, "holds": 0, "sells": 0, "mean_target": 0.0})

        curr_p = q["price"]
        mean_target = r.get("mean_target", 0.0)
        analyst_upside = ((mean_target - curr_p) / curr_p) * 100.0 if mean_target > curr_p else 0.0

        sent = c.get("sentiment", 0.0)
        cat_score = c.get("catalyst_score", 0.0)
        vol_surge = min(f["vol_ratio"], 5.0)

        # Run 100,000 - 1,000,000 path GPU simulation for candidate
        est_vol = 0.40 if f["vol_ratio"] <= 1.5 else min(0.35 + (f["vol_ratio"] * 0.05), 0.85)
        est_drift = 0.15 + (sent * 0.02) + (min(analyst_upside, 40.0) * 0.005)

        mc_res = gpu_engine.simulate_merton_jump_diffusion(
            current_price=curr_p,
            annual_volatility=est_vol,
            drift=est_drift,
            jump_intensity=3.0,
            jump_mean=0.04,
            jump_std=0.08,
            days=14,
            num_paths=100_000
        )

        prob_10pct = mc_res["upside_probabilities"].get("prob_touch_10pct", 0.30)
        prob_15pct = mc_res["upside_probabilities"].get("prob_touch_15pct", 0.20)
        prob_gain = min(prob_10pct * 1.5, 0.90)

        # Base composite score
        composite = (
            (sent * 1.5) +
            (cat_score * 1.2) +
            (vol_surge * 12.0) +
            (min(analyst_upside, 50.0) * 0.5) +
            (prob_15pct * 30.0)
        )

        # Compound with Q-Lab stochastic research signals if available
        qlab = qlab_map.get(sym)
        qlab_score = 0.0
        qlab_regime = "N/A"
        if qlab:
            qlab_score = qlab["compound_evidence_score"]
            qlab_regime = qlab["neural_sde_regime"]
            # Reward high Q-Lab compound score and super-diffusive momentum
            composite += (qlab_score / 100.0) * 15.0
            if qlab["hurst_exponent"] > 0.55:
                composite += 5.0

        scored.append({
            "symbol": sym,
            "composite_score": round(composite, 2),
            "prob_gain": round(prob_gain, 2),
            "prob_10pct": round(prob_10pct, 2),
            "prob_15pct": round(prob_15pct, 2),
            "price": curr_p,
            "ask": q["ask"],
            "bid": q["bid"],
            "vol_ratio": f["vol_ratio"],
            "analyst_upside_pct": round(analyst_upside, 2),
            "sentiment": sent,
            "catalyst_score": cat_score,
            "gpu_expected_price": mc_res["expected_price"],
            "gpu_take_profit": mc_res["recommended_triggers"]["take_profit_target"],
            "gpu_stop_loss": mc_res["recommended_triggers"]["trailing_stop_loss"],
            "qlab_score": qlab_score,
            "qlab_regime": qlab_regime,
            "articles": c.get("articles", [])
        })

    scored.sort(key=lambda x: x["composite_score"], reverse=True)
    return scored


if __name__ == "__main__":
    from nlp_catalyst_extractor import extract_catalysts
    candidates = extract_catalysts(min_score=1.0)
    results = analyze_candidates(candidates, include_market_watchlists=True)
    print(f"\nEvaluated {len(results)} candidate stocks with GPU acceleration:")
    for r in results[:7]:
        print(f"[{r['symbol']}] Composite: {r['composite_score']} | P(15% Gain): {r['prob_15pct']} | Px: ${r['price']} | VolSurge: {r['vol_ratio']}x | GPU Target: ${r['gpu_take_profit']}")
