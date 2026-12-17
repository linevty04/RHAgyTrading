import os
import re
import sys
import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Optional

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "trading_memory.db")
_PROD_DB_NORM = os.path.normcase(os.path.abspath(DB_PATH))
ACCOUNT_NUMBER = "YOUR_RH_ACCOUNT_ID"
logger = logging.getLogger("portfolio-monitor")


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

class PortfolioMonitor:
    def __init__(self, bridge):
        self.bridge = bridge

    def get_portfolio_status(self):
        # 1. Fetch broker portfolio totals
        res = self.bridge.call_tool("get_portfolio", {"account_number": ACCOUNT_NUMBER})
        data = {}
        if res and "structuredContent" in res:
            data = res["structuredContent"].get("data", {})
        elif res and "data" in res:
            data = res["data"]

        total_val = float(data.get("total_value", 0.0))
        equity_val = float(data.get("equity_value", 0.0))
        cash = float(data.get("cash", 0.0))
        bp_raw = data.get("buying_power")
        if isinstance(bp_raw, dict):
            bp = float(bp_raw.get("unleveraged_buying_power") or bp_raw.get("buying_power", cash))
        else:
            bp = float(bp_raw if bp_raw is not None else cash)
        options_val = float(data.get("options_value") or max(0.0, round(total_val - equity_val - cash, 4)))
        unsettled_val = float(data.get("unsettled_funds") or 0.0)
        if unsettled_val <= 0.0:
            try:
                ctrl_db = os.path.join(os.path.dirname(DB_PATH), "control.db")
                if os.path.exists(ctrl_db):
                    with closing(sqlite3.connect(f"file:{ctrl_db}?mode=ro", uri=True, timeout=30.0)) as cconn:
                        cconn.execute("PRAGMA busy_timeout=30000;")
                        crow = cconn.execute("SELECT value FROM state WHERE key='account'").fetchone()
                        if crow and crow[0]:
                            acct_obj = json.loads(crow[0])
                            unsettled_val = float(acct_obj.get("unsettled_funds") or 0.0)
                            if options_val <= 0.0 and float(acct_obj.get("options_value") or 0.0) > 0.0:
                                options_val = float(acct_obj.get("options_value") or 0.0)
            except Exception as e:
                logger.debug("control.db unsettled_funds fallback skipped: %s", e)
        unsettled_reinvested = round(max(0.0, unsettled_val - cash), 2)
        unsettled_unspent = round(min(max(0.0, cash), unsettled_val), 2)
        unsettled_pending_bp_credit = round(max(0.0, min(unsettled_val, cash - bp)), 2)

        # 2. Fetch live equity positions directly from Robinhood
        pos_res = self.bridge.call_tool("get_equity_positions", {"account_number": ACCOUNT_NUMBER})
        pos_data = {}
        if pos_res and "structuredContent" in pos_res:
            pos_data = pos_res["structuredContent"].get("data", {})
        elif pos_res and "data" in pos_res:
            pos_data = pos_res["data"]

        # Load transferred baselines if available
        baselines = {}
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                cur = conn.cursor()
                cur.execute("SELECT symbol, baseline_cost FROM transferred_cost_baselines")
                for r in cur.fetchall():
                    baselines[r[0]] = float(r[1])
        except Exception as e:
            logger.debug("transferred_cost_baselines lookup skipped: %s", e)

        positions = {}
        symbols_to_quote = []
        for p in pos_data.get("positions", []):
            sym = p.get("symbol")
            qty = float(p.get("shares_available_for_sells") or p.get("quantity") or 0.0)
            avg_buy = float(p.get("average_buy_price") or 0.0)
            if sym and avg_buy <= 0.01 and sym in baselines:
                avg_buy = baselines[sym]
            if sym and qty > 0:
                avg_r = round(avg_buy, 4)
                positions[sym] = {
                    "shares": qty,
                    "avg_cost": avg_r,
                    "total_cost": round(qty * avg_r, 4),
                    "current_price": avg_r,
                    "current_value": round(qty * avg_r, 4),
                    "unrealized_pnl": 0.0,
                    "unrealized_pnl_pct": 0.0
                }
                symbols_to_quote.append(sym)

        # 3. Fetch live quotes for active positions to compute exact PnL
        if symbols_to_quote:
            quotes_res = self.bridge.call_tool("get_equity_quotes", {"symbols": symbols_to_quote})
            q_data = {}
            if quotes_res and "structuredContent" in quotes_res:
                q_data = quotes_res["structuredContent"].get("data", {})
            elif quotes_res and "data" in quotes_res:
                q_data = quotes_res["data"]

            for r in q_data.get("results", []):
                q = r.get("quote", {})
                sym = q.get("symbol")
                if sym and sym in positions:
                    last_p = round(extract_current_price(q, fallback_price=positions[sym]["avg_cost"]), 4)
                    qty = positions[sym]["shares"]
                    avg_c = positions[sym]["avg_cost"]
                    cur_val = round(qty * last_p, 4)
                    pnl = round((last_p - avg_c) * qty, 4) if avg_c > 0 else 0.0
                    pnl_pct = round(((last_p - avg_c) / avg_c) * 100.0, 4) if avg_c > 0 else 0.0

                    positions[sym]["current_price"] = last_p
                    positions[sym]["current_value"] = cur_val
                    positions[sym]["unrealized_pnl"] = pnl
                    positions[sym]["unrealized_pnl_pct"] = pnl_pct

        if positions:
            equity_val = round(sum(p["current_value"] for p in positions.values()), 4)
            total_val = round(equity_val + options_val + cash, 4)

        # 4. Save snapshot and live positions to SQLite (skip writing mock data to production DB during tests)
        is_prod_db = os.path.normcase(os.path.abspath(DB_PATH)) == _PROD_DB_NORM
        is_mock_bridge = getattr(self.bridge, "__class__", None) and str(
            getattr(self.bridge.__class__, "__module__", "")
        ).startswith("unittest.mock")
        if not (is_prod_db and ("PYTEST_CURRENT_TEST" in os.environ or is_mock_bridge)):
            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cur = conn.cursor()
                    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                            timestamp TEXT PRIMARY KEY,
                            total_value REAL,
                            equity_value REAL,
                            cash REAL,
                            buying_power REAL,
                            options_value REAL DEFAULT 0.0,
                            unsettled_funds REAL DEFAULT 0.0
                        )
                    """)
                    ps_cols = {r[1] for r in cur.execute("PRAGMA table_info(portfolio_snapshots)").fetchall()}
                    if "options_value" not in ps_cols:
                        try:
                            cur.execute("ALTER TABLE portfolio_snapshots ADD COLUMN options_value REAL DEFAULT 0.0")
                            ps_cols.add("options_value")
                        except Exception as e:
                            logger.debug("portfolio_snapshots options_value alter skipped: %s", e)
                    if "unsettled_funds" not in ps_cols:
                        try:
                            cur.execute("ALTER TABLE portfolio_snapshots ADD COLUMN unsettled_funds REAL DEFAULT 0.0")
                            ps_cols.add("unsettled_funds")
                        except Exception as e:
                            logger.debug("portfolio_snapshots unsettled_funds alter skipped: %s", e)
                    if "options_value" in ps_cols and "unsettled_funds" in ps_cols:
                        cur.execute(
                            "INSERT OR REPLACE INTO portfolio_snapshots (timestamp, total_value, equity_value, options_value, cash, buying_power, unsettled_funds) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (now_str, total_val, equity_val, options_val, cash, bp, unsettled_val)
                        )
                    else:
                        cur.execute(
                            "INSERT OR REPLACE INTO portfolio_snapshots (timestamp, total_value, equity_value, cash, buying_power) VALUES (?, ?, ?, ?, ?)",
                            (now_str, total_val, equity_val, cash, bp)
                        )
                    cur.execute("""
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
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS position_highs (
                            symbol TEXT PRIMARY KEY,
                            peak_price REAL,
                            entry_cost REAL,
                            updated_at TEXT
                        )
                    """)
                    if positions:
                        placeholders = ",".join("?" for _ in positions)
                        cur.execute(f"DELETE FROM live_positions WHERE symbol NOT IN ({placeholders})", list(positions.keys()))
                        cur.execute(f"DELETE FROM position_highs WHERE symbol NOT IN ({placeholders})", list(positions.keys()))
                    else:
                        cur.execute("DELETE FROM live_positions")
                        cur.execute("DELETE FROM position_highs")

                    for sym, pos_info in positions.items():
                        shs = float(pos_info.get("shares", 0.0))
                        avg_c = round(float(pos_info.get("avg_cost", 0.0)), 4)
                        cur_px = round(float(pos_info.get("current_price", 0.0)), 4)
                        cur_v = round(shs * cur_px, 4)
                        upnl = round(float(pos_info.get("unrealized_pnl", 0.0)), 4)
                        upnl_pct = round(float(pos_info.get("unrealized_pnl_pct", 0.0)), 4)
                        cur.execute("""
                            INSERT OR REPLACE INTO live_positions 
                            (symbol, shares, avg_cost, current_price, current_value, unrealized_pnl, unrealized_pnl_pct, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """, (sym, shs, avg_c, cur_px, cur_v, upnl, upnl_pct, now_str))
                        h_row = cur.execute("SELECT peak_price FROM position_highs WHERE symbol = ?", (sym,)).fetchone()
                        anchor = max(avg_c, cur_px)
                        prev_peak = float(h_row[0]) if h_row and h_row[0] is not None else anchor
                        if prev_peak > anchor * 1.50:
                            prev_peak = anchor
                        peak_p = round(max(prev_peak, anchor), 4)
                        cur.execute(
                            "INSERT OR REPLACE INTO position_highs (symbol, peak_price, entry_cost, updated_at) VALUES (?, ?, ?, ?)",
                            (sym, peak_p, avg_c, now_str)
                        )
                    conn.commit()
            except Exception as e:
                logger.warning("Failed to persist portfolio snapshot to SQLite: %s", e)

        return {
            "total_value": total_val,
            "equity_value": equity_val,
            "options_value": options_val,
            "cash": cash,
            "buying_power": bp,
            "unsettled_funds": unsettled_val,
            "unsettled_reinvested": unsettled_reinvested,
            "unsettled_unspent": unsettled_unspent,
            "unsettled_pending_bp_credit": unsettled_pending_bp_credit,
            "positions": positions
        }
