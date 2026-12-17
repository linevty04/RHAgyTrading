import os
import sys
import json
import uuid
import sqlite3
import zoneinfo
from contextlib import closing
from datetime import datetime, time, timezone
from typing import Optional, Dict, Any, Tuple

PROD_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "trading_memory.db")
DB_PATH = PROD_DB_PATH
ACCOUNT_NUMBER = "YOUR_RH_ACCOUNT_ID"
QUARANTINED_CRYPTO_ACCOUNT = "YOUR_CRYPTO_ACCOUNT_ID"

CRYPTO_PATTERNS = ("-USD", "-USDT", "-USDC", "-EUR", "-GBP", "/USD", "/USDT")
KNOWN_CRYPTO_CURRENCIES = {
    "BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "ADA", "XRP", "DOT", "MATIC",
    "LINK", "UNI", "LTC", "BCH", "XLM", "ETC", "ALGO", "ATOM", "NEAR", "FIL",
    "BTCUSD", "ETHUSD", "SOLUSD", "DOGEUSD"
}


def is_crypto_symbol(symbol: str) -> bool:
    """Checks whether a symbol represents a cryptocurrency or currency pair."""
    s = str(symbol).strip().upper()
    for pat in CRYPTO_PATTERNS:
        if pat in s:
            return True
    if s in KNOWN_CRYPTO_CURRENCIES:
        return True
    return False


def get_current_market_session(dt: Optional[datetime] = None) -> str:
    """
    Determines whether regular_hours, extended_hours, all_day_hours, or weekend_recess is active.
    Uses America/New_York timezone for exact EDT/EST calendar awareness.

    Session Partition:
    - regular_hours: Mon-Fri 09:30 - 16:00 ET
    - extended_hours: Mon-Fri 07:00 - 09:30 ET and 16:00 - 20:00 ET
    - all_day_hours (Robinhood 24-Hour ATS):
        * Sun 20:00 - Mon 07:00 ET
        * Mon-Thu 20:00 - next day 07:00 ET
    - weekend_recess: Fri 20:00 ET through Sun 20:00 ET (market closed)
    """
    ny = zoneinfo.ZoneInfo("America/New_York")
    if dt is None:
        dt_ny = datetime.now(ny)
    elif dt.tzinfo is None:
        dt_ny = dt.replace(tzinfo=timezone.utc).astimezone(ny)
    else:
        dt_ny = dt.astimezone(ny)

    weekday = dt_ny.weekday()  # 0=Monday, ..., 4=Friday, 5=Saturday, 6=Sunday
    t = dt_ny.time()

    # 1. Weekend Recess: Friday 8:00 PM EDT to Sunday 8:00 PM EDT
    if weekday == 5:  # Saturday (all day)
        return "weekend_recess"
    if weekday == 6:  # Sunday
        if t < time(20, 0):
            return "weekend_recess"
        return "all_day_hours"  # Reopens Sunday at 20:00 ET
    if weekday == 4 and t >= time(20, 0):  # Friday after 20:00 ET
        return "weekend_recess"

    # 2. Weekdays (Monday through Friday before 20:00 ET)
    if time(9, 30) <= t < time(16, 0):
        return "regular_hours"
    elif (time(7, 0) <= t < time(9, 30)) or (time(16, 0) <= t < time(20, 0)):
        return "extended_hours"
    else:
        # Overnight ATS session: 20:00 - 24:00 and 00:00 - 07:00 ET
        return "all_day_hours"


def is_market_in_weekend_recess(dt: Optional[datetime] = None) -> bool:
    """Returns True if the market is currently in weekend recess (Friday 8 PM EDT to Sunday 8 PM EDT)."""
    return get_current_market_session(dt) == "weekend_recess"


def evaluate_spread_guard(
    quote: dict,
    max_spread: float = 0.05,
    session: str = "all_day_hours"
) -> Tuple[bool, str, float, float, float]:
    """
    Evaluates bid/ask spread against the uncrossed spread guard ceiling (<= $0.05).
    Returns (allowed, reason, bid, ask, spread).
    """
    bid = float(quote.get("bid_price") or quote.get("bid") or 0.0)
    ask = float(quote.get("ask_price") or quote.get("ask") or 0.0)

    if bid <= 0.0 or ask <= 0.0:
        return False, f"Illiquid quote: bid (${bid:.2f}) or ask (${ask:.2f}) is non-positive", bid, ask, 0.0

    if ask < bid:
        return False, f"Crossed market: bid ${bid:.2f} > ask ${ask:.2f}", bid, ask, round(ask - bid, 4)

    spread = round(ask - bid, 4)
    if spread > max_spread + 1e-6:
        return False, f"Spread guard exceeded: spread ${spread:.2f} > ${max_spread:.2f} in {session}", bid, ask, spread

    return True, "Passed spread guard", bid, ask, spread


def calculate_uncrossed_limit_price(
    bid: float,
    ask: float,
    side: str,
    target_price: Optional[float] = None
) -> float:
    """
    Calculates an uncrossed pegged limit price:
    - If target_price provided:
        - Buy: clamp target_price <= ask (never cross above ask)
        - Sell: clamp target_price >= bid (never cross below bid)
    - If target_price omitted:
        - Buy: peg to ask or midpoint
        - Sell: peg to bid or midpoint
    """
    if target_price is None:
        return round((bid + ask) / 2.0, 2)

    if side.lower() == "buy":
        return min(round(target_price, 2), round(ask, 2)) if ask > 0 else round(target_price, 2)
    else:
        return max(round(target_price, 2), round(bid, 2)) if bid > 0 else round(target_price, 2)


def format_quantity(quantity: float) -> str:
    """Formats share quantity for Robinhood, supporting fractional shares properly without overshooting."""
    if not (0.0 < quantity < 1.0) and abs(quantity - round(quantity)) < 1e-6:
        return str(int(round(quantity)))
    return f"{quantity:.6f}".rstrip('0').rstrip('.')


class TradeExecutor:
    def __init__(self, bridge, account_number: str = ACCOUNT_NUMBER):
        self.bridge = bridge
        self.account_number = account_number or ACCOUNT_NUMBER

    def execute_buy(self, symbol, quantity, limit_price, rationale="", quote=None):
        ref_id = str(uuid.uuid4())

        # Crypto quarantine fast-fail
        if self.account_number == QUARANTINED_CRYPTO_ACCOUNT or is_crypto_symbol(symbol):
            print(f"[EXECUTOR] Crypto quarantine violation for symbol {symbol} or account {self.account_number}. Order rejected.")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "buy",
                "quantity": quantity,
                "price": limit_price,
                "state": "blocked",
                "reason": "Crypto trading prohibited under strict quarantine"
            }

        session = get_current_market_session()

        # Weekend recess check
        if session == "weekend_recess":
            print(f"[EXECUTOR] Order for {symbol} ({quantity} shs) held: Market in weekend recess (Friday 8 PM - Sunday 8 PM EDT).")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "buy",
                "quantity": quantity,
                "price": limit_price,
                "state": "weekend_recess_halted"
            }

        is_fractional = (0.0 < quantity < 1.0) or (abs(quantity - round(quantity)) >= 1e-6)

        # Off-hours whole-share enforcement
        if session in ("extended_hours", "all_day_hours"):
            if is_fractional:
                if int(quantity) >= 1:
                    quantity = int(quantity)
                    is_fractional = False
                else:
                    print(f"[EXECUTOR] Fractional BUY order for {symbol} ({quantity} shs) held: Broker strictly allows fractional routing during regular_hours.")
                    return {
                        "order_id": ref_id,
                        "symbol": symbol,
                        "side": "buy",
                        "quantity": quantity,
                        "price": limit_price,
                        "state": "held_for_regular_hours"
                    }
        elif is_fractional and session != "regular_hours":
            print(f"[EXECUTOR] Fractional BUY order for {symbol} ({quantity} shs) held: Broker strictly allows fractional routing during regular_hours.")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "buy",
                "quantity": quantity,
                "price": limit_price,
                "state": "held_for_regular_hours"
            }

        # Spread guard validation and uncrossed limit pegging
        if session in ("extended_hours", "all_day_hours") and quote is not None:
            bid = float(quote.get("bid_price") or quote.get("bid") or 0.0)
            ask = float(quote.get("ask_price") or quote.get("ask") or 0.0)
            if bid <= 0 or ask <= 0 or ask < bid:
                reason = f"Crossed or invalid quote: Bid ${bid:.2f}, Ask ${ask:.2f}"
                print(f"[EXECUTOR] {reason} for {symbol}. Order blocked.")
                return {
                    "order_id": ref_id,
                    "symbol": symbol,
                    "side": "buy",
                    "quantity": quantity,
                    "price": limit_price,
                    "state": "blocked",
                    "reason": reason
                }
            spread = ask - bid
            if spread > 0.05 + 1e-6:
                reason = f"Spread guard exceeded: spread ${spread:.2f} > $0.05"
                print(f"[EXECUTOR] {reason} for {symbol} in {session}. Order blocked.")
                return {
                    "order_id": ref_id,
                    "symbol": symbol,
                    "side": "buy",
                    "quantity": quantity,
                    "price": limit_price,
                    "state": "blocked",
                    "reason": reason
                }
            # Uncrossed limit pegging: clamp buy limit <= ask
            if ask > 0:
                limit_price = min(limit_price, ask)

        print(f"[EXECUTOR] Reviewing BUY order ({session}): {quantity} shares of {symbol} at ${limit_price:.2f}...")

        if is_fractional:
            review_params = {
                "account_number": self.account_number,
                "symbol": symbol,
                "side": "buy",
                "type": "market",
                "quantity": format_quantity(quantity),
                "market_hours": "regular_hours",
                "time_in_force": "gfd"
            }
        else:
            review_params = {
                "account_number": self.account_number,
                "symbol": symbol,
                "side": "buy",
                "type": "limit",
                "quantity": format_quantity(quantity),
                "limit_price": f"{limit_price:.2f}",
                "market_hours": session,
                "time_in_force": "gfd"
            }

        rev_res = self.bridge.call_tool("review_equity_order", review_params)
        rev_data = {}
        if rev_res and "structuredContent" in rev_res:
            rev_data = rev_res["structuredContent"].get("data", {})
        elif rev_res and "data" in rev_res:
            rev_data = rev_res["data"]

        order_checks = rev_data.get("order_checks")

        # Fallback handling for ATS untradable alert
        if isinstance(order_checks, dict) and order_checks.get("alertType") == "EQUITY_ALL_DAY_TRADING_ERROR":
            print(f"[EXECUTOR] Symbol {symbol} untradable in all_day_hours. Routing fallback to extended_hours...")
            review_params["market_hours"] = "extended_hours"
            rev_res = self.bridge.call_tool("review_equity_order", review_params)
            rev_data = {}
            if rev_res and "structuredContent" in rev_res:
                rev_data = rev_res["structuredContent"].get("data", {})
            elif rev_res and "data" in rev_res:
                rev_data = rev_res["data"]
            order_checks = rev_data.get("order_checks")

        if isinstance(order_checks, dict) and order_checks.get("alertType") == "EQUITY_NOT_ENOUGH_BP":
            details = order_checks.get("equityNotEnoughBpAlertDetails", {})
            needed = details.get("depositAmount", {}).get("amount", "unknown")
            print(f"[EXECUTOR] Cannot place BUY order: Insufficient settled buying power (Requires ${needed} more settled cash).")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "buy",
                "quantity": quantity,
                "price": limit_price,
                "state": "insufficient_buying_power"
            }

        # Strict Pre-Trade Simulation Gate: require order_checks == {}
        if order_checks is None or not isinstance(order_checks, dict) or len(order_checks) > 0:
            print(f"[EXECUTOR] Pre-trade broker review failed for {symbol}: {order_checks}")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "buy",
                "quantity": quantity,
                "price": limit_price,
                "state": "blocked",
                "reason": f"Broker review failed clearance: {order_checks}"
            }

        place_params = dict(review_params)
        place_params["ref_id"] = ref_id

        print(f"[EXECUTOR] Placing BUY order on Account {self.account_number}...")
        order_res = self.bridge.call_tool("place_equity_order", place_params)

        order_data = {}
        if order_res and "structuredContent" in order_res:
            order_data = order_res["structuredContent"].get("data", {}).get("order", {})
        elif order_res and "data" in order_res:
            order_data = order_res["data"].get("order", {})

        if not order_data or not order_data.get("id"):
            print(f"[EXECUTOR] Order submission failed or rejected by Robinhood.")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "buy",
                "quantity": quantity,
                "price": limit_price,
                "state": "rejected"
            }

        order_id = order_data.get("id")
        state = order_data.get("state", "submitted")
        avg_price = float(order_data.get("average_price") or limit_price)

        print(f"[EXECUTOR] Order {order_id} state: {state}")

        confirm_res = self.bridge.call_tool("get_equity_orders", {
            "account_number": self.account_number,
            "order_id": order_id
        })
        if confirm_res:
            orders = []
            if "structuredContent" in confirm_res:
                orders = confirm_res["structuredContent"].get("data", {}).get("orders", [])
            elif "data" in confirm_res:
                orders = confirm_res["data"].get("orders", [])
            if orders:
                state = orders[0].get("state", state)
                avg_price = float(orders[0].get("average_price") or avg_price)
                print(f"[EXECUTOR] Confirmed Order {order_id} state: {state} (avg fill: ${avg_price})")

        try:
            is_prod_db = os.path.normcase(os.path.abspath(DB_PATH)) == os.path.normcase(os.path.abspath(PROD_DB_PATH))
            if not (is_prod_db and ("PYTEST_CURRENT_TEST" in os.environ or str(order_id).startswith(("ord-", "eq-", "fallback-", "mock-")))):
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cur = conn.cursor()
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS trades (
                            order_id TEXT PRIMARY KEY,
                            symbol TEXT,
                            side TEXT,
                            quantity REAL,
                            price REAL,
                            order_type TEXT,
                            status TEXT,
                            catalyst_rationale TEXT,
                            created_at TEXT,
                            average_cost REAL,
                            realized_pnl REAL
                        )
                    """)
                    t_cols = {r[1] for r in cur.execute("PRAGMA table_info(trades)").fetchall()}
                    if "average_cost" not in t_cols:
                        try:
                            cur.execute("ALTER TABLE trades ADD COLUMN average_cost REAL")
                        except Exception:
                            pass
                    if "realized_pnl" not in t_cols:
                        try:
                            cur.execute("ALTER TABLE trades ADD COLUMN realized_pnl REAL")
                        except Exception:
                            pass
                    now_str = datetime.now(timezone.utc).isoformat()
                    cur.execute(
                        "INSERT OR REPLACE INTO trades (order_id, symbol, side, quantity, price, order_type, status, catalyst_rationale, created_at, average_cost, realized_pnl) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (order_id, symbol, "buy", quantity, avg_price, "limit", state, rationale, now_str, avg_price, 0.0)
                    )
                    conn.commit()
        except Exception as e:
            print(f"[EXECUTOR] Error recording trade in DB: {e}")

        return {
            "order_id": order_id,
            "symbol": symbol,
            "side": "buy",
            "quantity": quantity,
            "price": avg_price,
            "state": state
        }

    def execute_sell(self, symbol, quantity, limit_price, rationale="", quote=None):
        ref_id = str(uuid.uuid4())

        # Crypto quarantine fast-fail
        if self.account_number == QUARANTINED_CRYPTO_ACCOUNT or is_crypto_symbol(symbol):
            print(f"[EXECUTOR] Crypto quarantine violation for symbol {symbol} or account {self.account_number}. Order rejected.")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "sell",
                "quantity": quantity,
                "price": limit_price,
                "state": "blocked",
                "reason": "Crypto trading prohibited under strict quarantine"
            }

        session = get_current_market_session()

        # Weekend recess check
        if session == "weekend_recess":
            print(f"[EXECUTOR] Sell order for {symbol} ({quantity} shs) held: Market in weekend recess (Friday 8 PM - Sunday 8 PM EDT).")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "sell",
                "quantity": quantity,
                "price": limit_price,
                "state": "weekend_recess_halted"
            }

        is_fractional = (0.0 < quantity < 1.0) or (abs(quantity - round(quantity)) >= 1e-6)

        # Off-hours whole-share enforcement
        if session in ("extended_hours", "all_day_hours"):
            if is_fractional:
                if int(quantity) >= 1:
                    quantity = int(quantity)
                    is_fractional = False
                else:
                    print(f"[EXECUTOR] Fractional SELL order for {symbol} ({quantity} shs) held: Broker strictly allows fractional routing during regular_hours.")
                    return {
                        "order_id": ref_id,
                        "symbol": symbol,
                        "side": "sell",
                        "quantity": quantity,
                        "price": limit_price,
                        "state": "held_for_regular_hours"
                    }
        elif is_fractional and session != "regular_hours":
            print(f"[EXECUTOR] Fractional SELL order for {symbol} ({quantity} shs) held: Broker strictly allows fractional routing during regular_hours.")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "sell",
                "quantity": quantity,
                "price": limit_price,
                "state": "held_for_regular_hours"
            }

        # Spread guard validation and uncrossed limit pegging
        if session in ("extended_hours", "all_day_hours") and quote is not None:
            bid = float(quote.get("bid_price") or quote.get("bid") or 0.0)
            ask = float(quote.get("ask_price") or quote.get("ask") or 0.0)
            if bid <= 0 or ask <= 0 or ask < bid:
                reason = f"Crossed or invalid quote: Bid ${bid:.2f}, Ask ${ask:.2f}"
                print(f"[EXECUTOR] {reason} for {symbol}. Sell blocked.")
                return {
                    "order_id": ref_id,
                    "symbol": symbol,
                    "side": "sell",
                    "quantity": quantity,
                    "price": limit_price,
                    "state": "blocked",
                    "reason": reason
                }
            spread = ask - bid
            if spread > 0.05 + 1e-6:
                reason = f"Spread guard exceeded: spread ${spread:.2f} > $0.05"
                print(f"[EXECUTOR] {reason} for {symbol} in {session}. Sell blocked.")
                return {
                    "order_id": ref_id,
                    "symbol": symbol,
                    "side": "sell",
                    "quantity": quantity,
                    "price": limit_price,
                    "state": "blocked",
                    "reason": reason
                }
            # Uncrossed limit pegging: clamp sell limit >= bid
            if bid > 0:
                limit_price = max(limit_price, bid)

        print(f"[EXECUTOR] Reviewing SELL order ({session}): {quantity} shares of {symbol} at ${limit_price:.2f} (Limit)...")

        if is_fractional:
            review_params = {
                "account_number": self.account_number,
                "symbol": symbol,
                "side": "sell",
                "type": "market",
                "quantity": format_quantity(quantity),
                "market_hours": "regular_hours",
                "time_in_force": "gfd"
            }
        else:
            review_params = {
                "account_number": self.account_number,
                "symbol": symbol,
                "side": "sell",
                "type": "limit",
                "quantity": format_quantity(quantity),
                "limit_price": f"{limit_price:.2f}",
                "market_hours": session,
                "time_in_force": "gfd"
            }

        rev_res = self.bridge.call_tool("review_equity_order", review_params)
        rev_data = {}
        if rev_res and "structuredContent" in rev_res:
            rev_data = rev_res["structuredContent"].get("data", {})
        elif rev_res and "data" in rev_res:
            rev_data = rev_res["data"]

        order_checks = rev_data.get("order_checks")

        # Fallback handling for ATS untradable alert
        if isinstance(order_checks, dict) and order_checks.get("alertType") == "EQUITY_ALL_DAY_TRADING_ERROR":
            print(f"[EXECUTOR] Symbol {symbol} untradable in all_day_hours. Routing fallback to extended_hours...")
            review_params["market_hours"] = "extended_hours"
            rev_res = self.bridge.call_tool("review_equity_order", review_params)
            rev_data = {}
            if rev_res and "structuredContent" in rev_res:
                rev_data = rev_res["structuredContent"].get("data", {})
            elif rev_res and "data" in rev_res:
                rev_data = rev_res["data"]
            order_checks = rev_data.get("order_checks")

        # Strict Pre-Trade Simulation Gate: require order_checks == {}
        if order_checks is None or not isinstance(order_checks, dict) or len(order_checks) > 0:
            print(f"[EXECUTOR] Pre-trade broker review failed for {symbol}: {order_checks}")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "sell",
                "quantity": quantity,
                "price": limit_price,
                "state": "blocked",
                "reason": f"Broker review failed clearance: {order_checks}"
            }

        place_params = dict(review_params)
        place_params["ref_id"] = ref_id

        print(f"[EXECUTOR] Placing SELL order on Account {self.account_number}...")
        order_res = self.bridge.call_tool("place_equity_order", place_params)

        order_data = {}
        if order_res and "structuredContent" in order_res:
            order_data = order_res["structuredContent"].get("data", {}).get("order", {})
        elif order_res and "data" in order_res:
            order_data = order_res["data"].get("order", {})

        if not order_data or not order_data.get("id"):
            print(f"[EXECUTOR] Sell order submission failed or rejected by Robinhood.")
            return {
                "order_id": ref_id,
                "symbol": symbol,
                "side": "sell",
                "quantity": quantity,
                "price": limit_price,
                "state": "rejected"
            }

        order_id = order_data.get("id")
        state = order_data.get("state", "submitted")
        avg_price = float(order_data.get("average_price") or limit_price)

        print(f"[EXECUTOR] Sell Order {order_id} state: {state}")

        confirm_res = self.bridge.call_tool("get_equity_orders", {
            "account_number": self.account_number,
            "order_id": order_id
        })
        if confirm_res:
            orders = []
            if "structuredContent" in confirm_res:
                orders = confirm_res["structuredContent"].get("data", {}).get("orders", [])
            elif "data" in confirm_res:
                orders = confirm_res["data"].get("orders", [])
            if orders:
                state = orders[0].get("state", state)
                avg_price = float(orders[0].get("average_price") or avg_price)
                print(f"[EXECUTOR] Confirmed Sell Order {order_id} state: {state} (avg fill: ${avg_price})")

        pos_avg_cost = None
        realized_pnl = None
        try:
            is_prod_db = os.path.normcase(os.path.abspath(DB_PATH)) == os.path.normcase(os.path.abspath(PROD_DB_PATH))
            if not (is_prod_db and ("PYTEST_CURRENT_TEST" in os.environ or str(order_id).startswith(("ord-", "eq-", "fallback-", "mock-")))):
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cur = conn.cursor()
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS trades (
                            order_id TEXT PRIMARY KEY,
                            symbol TEXT,
                            side TEXT,
                            quantity REAL,
                            price REAL,
                            order_type TEXT,
                            status TEXT,
                            catalyst_rationale TEXT,
                            created_at TEXT,
                            average_cost REAL,
                            realized_pnl REAL
                        )
                    """)
                    t_cols = {r[1] for r in cur.execute("PRAGMA table_info(trades)").fetchall()}
                    if "average_cost" not in t_cols:
                        try:
                            cur.execute("ALTER TABLE trades ADD COLUMN average_cost REAL")
                        except Exception:
                            pass
                    if "realized_pnl" not in t_cols:
                        try:
                            cur.execute("ALTER TABLE trades ADD COLUMN realized_pnl REAL")
                        except Exception:
                            pass
                    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    if "live_positions" in tables:
                        lp_cols = {r[1] for r in cur.execute("PRAGMA table_info(live_positions)").fetchall()}
                        cost_col = "avg_cost" if "avg_cost" in lp_cols else ("average_cost" if "average_cost" in lp_cols else None)
                        if cost_col:
                            lp_row = cur.execute(f"SELECT {cost_col} FROM live_positions WHERE symbol = ?", (symbol,)).fetchone()
                            if lp_row and lp_row[0] is not None and float(lp_row[0]) > 0:
                                pos_avg_cost = float(lp_row[0])
                    if pos_avg_cost is None:
                        b_row = cur.execute(
                            "SELECT SUM(quantity * price) / SUM(quantity) FROM trades WHERE symbol = ? AND LOWER(COALESCE(side,'')) = 'buy' AND LOWER(COALESCE(status,'')) = 'filled' AND quantity > 0 AND price > 0",
                            (symbol,)
                        ).fetchone()
                        if b_row and b_row[0] is not None and float(b_row[0]) > 0:
                            pos_avg_cost = float(b_row[0])
                    if pos_avg_cost is not None and pos_avg_cost > 0:
                        realized_pnl = round((avg_price - pos_avg_cost) * float(quantity), 2)
                    now_str = datetime.now(timezone.utc).isoformat()
                    cur.execute(
                        "INSERT OR REPLACE INTO trades (order_id, symbol, side, quantity, price, order_type, status, catalyst_rationale, created_at, average_cost, realized_pnl) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (order_id, symbol, "sell", quantity, avg_price, "limit", state, rationale, now_str, pos_avg_cost, realized_pnl)
                    )
                    conn.commit()
        except Exception as e:
            print(f"[EXECUTOR] Error recording trade in DB: {e}")

        return {
            "order_id": order_id,
            "symbol": symbol,
            "side": "sell",
            "quantity": quantity,
            "price": avg_price,
            "average_cost": pos_avg_cost,
            "realized_pnl": realized_pnl,
            "state": state
        }


def execute_equity_trade(
    symbol: str,
    side: str,
    quantity: int,
    session: str,
    quote: dict,
    limit_price: Optional[float] = None,
    broker_bridge: Any = None,
    account_number: str = ACCOUNT_NUMBER
) -> dict:
    """
    Executes an equity trade adhering to 24/7 ATS session rules, uncrossed spread guards (<= $0.05),
    strict zero crypto quarantine, and broker review simulation clearance (order_checks == {}).
    Fulfills Interface Contract 3.
    """
    if str(account_number) == QUARANTINED_CRYPTO_ACCOUNT or is_crypto_symbol(symbol):
        return {
            "order_id": str(uuid.uuid4()),
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": limit_price or 0.0,
            "state": "blocked",
            "reason": "Crypto assets and quarantined accounts are prohibited"
        }

    if session not in ("regular_hours", "extended_hours", "all_day_hours", "weekend_recess"):
        return {
            "order_id": str(uuid.uuid4()),
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": limit_price or 0.0,
            "state": "blocked",
            "reason": f"Invalid market session: {session}"
        }

    if session == "weekend_recess":
        return {
            "order_id": str(uuid.uuid4()),
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": limit_price or 0.0,
            "state": "weekend_recess_halted"
        }

    # In off-hours sessions, enforce spread guard
    if session in ("extended_hours", "all_day_hours") and quote:
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote, max_spread=0.05, session=session)
        if not allowed:
            return {
                "order_id": str(uuid.uuid4()),
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "price": limit_price or 0.0,
                "state": "blocked",
                "reason": reason
            }

    bid = float(quote.get("bid_price") or quote.get("bid") or 0.0) if quote else 0.0
    ask = float(quote.get("ask_price") or quote.get("ask") or 0.0) if quote else 0.0

    if limit_price is None:
        if side.lower() == "buy":
            limit_price = ask if ask > 0 else (bid if bid > 0 else 1.0)
        else:
            limit_price = bid if bid > 0 else (ask if ask > 0 else 1.0)
    else:
        limit_price = calculate_uncrossed_limit_price(bid, ask, side, limit_price)

    executor = TradeExecutor(broker_bridge, account_number=account_number)
    if side.lower() == "buy":
        return executor.execute_buy(symbol, quantity, limit_price, rationale="execute_equity_trade", quote=quote)
    else:
        return executor.execute_sell(symbol, quantity, limit_price, rationale="execute_equity_trade", quote=quote)
