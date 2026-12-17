#!/usr/bin/env python3
"""
options_live_runner.py - Engine 8: Autonomous Level 2 Options Trading Pipeline
Integrated into Google Antigravity Continuous 24/7 Trading Architecture.

Account: Robinhood Brokerage Account YOUR_RH_ACCOUNT_ID (option_level_2, agentic_allowed: true)
Hardware: NVIDIA GeForce RTX 4080 (16GB GDDR6X, CUDA 12.1 Tensor Cores)

Strategies:
1. Cash-Secured Puts (CSPs): Premium harvesting, 100% cash-collateralized (Strike * 100 <= Cash).
2. Defined-Risk Momentum Breakouts: Long calls/puts on explosive GPU/OFI/OSINT catalysts.
   Strict Quarter-Kelly debit sizing ($50–$150), strictly cash-covered.
3. Automated Lifecycle & Harvest:
   - Take-Profit: +50% gain target
   - Stop-Loss: -35% drawdown limit
   - Expiration Defense: 3:00 PM ET closeout on DTE=0
"""

import os
import re
import sys
import json
import math
import time
import uuid
import sqlite3
import logging
from contextlib import closing
from typing import Any, Dict, List, Optional, Union, Set
from pathlib import Path
from datetime import datetime, timezone, timedelta
import zoneinfo

# Add paths
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
OPTIONS_DIR = os.path.join(ROOT_DIR, "Options_Trading_Campaign")
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, "engine"))
sys.path.append(OPTIONS_DIR)

class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()

try:
    import weekend_historical_regression as _whr
    from weekend_historical_regression import (
        load_calibrated_regression_parameters,
        DEFAULT_STRATEGY_OPTIONS
    )
except ImportError:
    try:
        import engine.weekend_historical_regression as _whr
        from engine.weekend_historical_regression import (
            load_calibrated_regression_parameters,
            DEFAULT_STRATEGY_OPTIONS
        )
    except ImportError:
        _whr = None
        load_calibrated_regression_parameters = None
        DEFAULT_STRATEGY_OPTIONS = "level2_options_momentum"

if _whr and hasattr(_whr, "ro_connect"):
    def _safe_ro_connect(db_path, timeout=30.0):
        from pathlib import Path
        p = Path(db_path).resolve().as_posix()
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=timeout, factory=_ClosingConnection)
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn
    _whr.ro_connect = _safe_ro_connect


try:
    from rh_options_bridge import RobinhoodOptionsBridge, OptionOrderPayload, OrderLeg
except ImportError:
    RobinhoodOptionsBridge = None
    OptionOrderPayload = None
    OrderLeg = None

try:
    from gpu_options_pricer import GPUOptionsPricer
except ImportError:
    GPUOptionsPricer = None

try:
    from risk_guard import OptionsRiskGuard
except ImportError:
    OptionsRiskGuard = None

try:
    from options_strategies import StrategyMatrix, StrategyCandidate
except ImportError:
    StrategyMatrix = None
    StrategyCandidate = None

try:
    from live_radar_scanner import LiveRadarScanner
except ImportError:
    LiveRadarScanner = None

try:
    from osint_radar import OSINTRadar
except ImportError:
    OSINTRadar = None

# Logging setup (deferred to configure_logging() so library imports never touch live log files)
LOG_PATH = os.path.join(ROOT_DIR, "logs", "options_execution.log")
logger = logging.getLogger("options_live_runner")


def configure_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [OPTIONS-ENGINE] [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )

DB_PATH = os.path.join(ROOT_DIR, "database", "trading_memory.db")
_PROD_DB_NORM = os.path.normcase(os.path.abspath(DB_PATH))
ACCOUNT_NUMBER = "YOUR_RH_ACCOUNT_ID"


def get_symbol_catalyst_score(
    symbol: str,
    discovery_db_path: Optional[Union[str, Path]] = None,
    max_age_hours: int = 24
) -> float:
    """
    Retrieves the net catalyst score for an underlying symbol within max_age_hours from discovery.db.
    """
    disc_db = Path(discovery_db_path) if discovery_db_path else (Path(DB_PATH).parent / "discovery.db")
    if not disc_db.exists():
        return 0.0
    try:
        now_dt = datetime.now(timezone.utc)
        cutoff = (now_dt - timedelta(hours=max_age_hours)).isoformat()
        now_iso = now_dt.isoformat()
        with closing(sqlite3.connect(f"file:{disc_db.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            c_cols = {r[1] for r in conn.execute("PRAGMA table_info(catalysts)").fetchall()}
            if "expires_at" in c_cols:
                rows = conn.execute(
                    "SELECT direction, score FROM catalysts WHERE symbol = ? AND REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') >= ? AND ABS(direction) > 0.01 AND (expires_at IS NULL OR expires_at = '' OR REPLACE(REPLACE(expires_at, ' ', 'T'), 'Z', '+00:00') > ?) ORDER BY REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') DESC LIMIT 5",
                    (symbol, cutoff, now_iso)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT direction, score FROM catalysts WHERE symbol = ? AND REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') >= ? AND ABS(direction) > 0.01 ORDER BY REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') DESC LIMIT 5",
                    (symbol, cutoff)
                ).fetchall()
            if rows:
                return float(sum(r[0] * r[1] for r in rows))
    except Exception as e:
        logger.debug(f"Could not load catalyst score for {symbol}: {e}")
    return 0.0


def filter_candidate_options(
    candidates: List[Dict[str, Any]],
    min_catalyst_score: float = 0.70,
    discovery_db_path: Optional[Union[str, Path]] = None
) -> List[Dict[str, Any]]:
    """
    Enforces the calibrated min_catalyst_score hurdle on candidate options.
    Rejects any candidate whose catalyst score is below min_catalyst_score.
    """
    passed = []
    for cand in candidates:
        sym = cand.get("symbol") or cand.get("ticker") or ""
        score = cand.get("catalyst_score")
        if score is None:
            score = get_symbol_catalyst_score(sym, discovery_db_path=discovery_db_path)
            if score == 0.0:
                score = float(cand.get("sentiment", cand.get("osint_bias", 0.0)) or 0.0)
        cand["catalyst_score"] = float(score)
        opt_type = str(cand.get("option_type") or cand.get("type") or "").lower()
        score_f = float(score)
        hurdle_f = float(min_catalyst_score)
        is_aligned_put = (opt_type == "put" and score_f <= -hurdle_f)
        if score_f >= hurdle_f or is_aligned_put:
            passed.append(cand)
        else:
            logger.info(
                f"Candidate {sym} rejected by catalyst hurdle: score={score:.2f} < hurdle={min_catalyst_score:.2f}"
            )
    return passed


def get_24h_churn_symbols(db_path: Optional[Union[str, Path]] = None, cutoff_hours: int = 24) -> Set[str]:
    """
    Queries 24-hour closed options, core equity sells, and experimental tactical exits
    to prevent churn across options_trades, trades, and experimental_trades tables.
    """
    target_db = Path(db_path) if db_path else Path(DB_PATH)
    churn_symbols: Set[str] = set()
    if not target_db.exists():
        return churn_symbols

    cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=cutoff_hours)).isoformat()
    try:
        with closing(sqlite3.connect(f"file:{target_db.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)) as conn_churn:
            conn_churn.execute("PRAGMA busy_timeout=30000;")
            tables = {r[0] for r in conn_churn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

            # 1. Closed options positions
            if "options_trades" in tables:
                try:
                    ot_cols = {r[1] for r in conn_churn.execute("PRAGMA table_info(options_trades)").fetchall()}
                    if "closed_at" in ot_cols:
                        opt_sells = conn_churn.execute(
                            "SELECT DISTINCT symbol FROM options_trades WHERE (position_effect = 'close' OR side = 'sell') AND (REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ? OR REPLACE(REPLACE(closed_at, ' ', 'T'), 'Z', '+00:00') >= ?)",
                            (cutoff_24h, cutoff_24h)
                        ).fetchall()
                    else:
                        opt_sells = conn_churn.execute(
                            "SELECT DISTINCT symbol FROM options_trades WHERE (position_effect = 'close' OR side = 'sell') AND REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ?",
                            (cutoff_24h,)
                        ).fetchall()
                    churn_symbols.update(r[0] for r in opt_sells if r[0])
                except Exception as e_opt:
                    logger.debug("24h anti-churn options_trades query skipped: %s", e_opt)

            # 2. Core equity sells
            if "trades" in tables:
                try:
                    tr_cols = {r[1] for r in conn_churn.execute("PRAGMA table_info(trades)").fetchall()}
                    if "last_trade_time" in tr_cols:
                        eq_sells = conn_churn.execute(
                            "SELECT DISTINCT symbol FROM trades WHERE side = 'sell' AND (REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ? OR REPLACE(REPLACE(last_trade_time, ' ', 'T'), 'Z', '+00:00') >= ?)",
                            (cutoff_24h, cutoff_24h)
                        ).fetchall()
                    else:
                        eq_sells = conn_churn.execute(
                            "SELECT DISTINCT symbol FROM trades WHERE side = 'sell' AND REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ?",
                            (cutoff_24h,)
                        ).fetchall()
                    churn_symbols.update(r[0] for r in eq_sells if r[0])
                except Exception as e_tr:
                    logger.debug("24h anti-churn trades query skipped: %s", e_tr)

            # 3. Experimental tactical sells
            if "experimental_trades" in tables:
                try:
                    et_cols = {r[1] for r in conn_churn.execute("PRAGMA table_info(experimental_trades)").fetchall()}
                    if "closed_at" in et_cols:
                        exp_sells = conn_churn.execute(
                            "SELECT DISTINCT symbol FROM experimental_trades WHERE side = 'sell' AND (REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ? OR REPLACE(REPLACE(closed_at, ' ', 'T'), 'Z', '+00:00') >= ?)",
                            (cutoff_24h, cutoff_24h)
                        ).fetchall()
                    else:
                        exp_sells = conn_churn.execute(
                            "SELECT DISTINCT symbol FROM experimental_trades WHERE side = 'sell' AND REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ?",
                            (cutoff_24h,)
                        ).fetchall()
                    churn_symbols.update(r[0] for r in exp_sells if r[0])
                except Exception as e_exp:
                    logger.debug("24h anti-churn experimental_trades query skipped: %s", e_exp)
    except Exception as e_churn:
        logger.warning(f"Error querying 24h anti-churn for options: {e_churn}")

    return churn_symbols


def is_regular_market_hours(dt: Optional[datetime] = None) -> bool:
    """Checks if current time is within regular US exchange hours (honoring NYSE holidays and 13:00 ET early closes)."""
    try:
        ny = zoneinfo.ZoneInfo("America/New_York")
    except Exception:
        ny = timezone(timedelta(hours=-4))

    if dt is None:
        now_ny = datetime.now(ny)
    elif dt.tzinfo is None:
        now_ny = dt.replace(tzinfo=timezone.utc).astimezone(ny)
    else:
        now_ny = dt.astimezone(ny)

    weekday = now_ny.weekday()  # 0 = Monday, 4 = Friday
    if weekday > 4:  # Weekend
        return False

    close_float = 16.0
    try:
        from trading_control.calendar import is_nyse_holiday, get_nyse_early_close_time
        if is_nyse_holiday(now_ny.date()):
            return False
        early_t = get_nyse_early_close_time(now_ny.date())
        if early_t is not None:
            close_float = early_t.hour + early_t.minute / 60.0
    except Exception:
        pass

    time_float = now_ny.hour + now_ny.minute / 60.0
    return 9.5 <= time_float < close_float

def record_option_trade(trade_data: dict, db_path: Optional[str] = None):
    """Logs an executed option trade to database/trading_memory.db."""
    target_db = db_path or DB_PATH
    is_prod_db = os.path.normcase(os.path.abspath(target_db)) == _PROD_DB_NORM
    oid_str = str(trade_data.get("order_id") or "")
    sym_str = str(trade_data.get("symbol") or "").upper()
    if is_prod_db and (
        "PYTEST_CURRENT_TEST" in os.environ
        or oid_str.startswith(("ord-", "mock-", "sim-", "test-"))
        or any(tag in sym_str for tag in ("TEST", "MOCK", "SYNTH", "DUMMY"))
    ):
        return
    try:
        with closing(sqlite3.connect(target_db, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            c = conn.cursor()
            c.execute("""
                CREATE TABLE IF NOT EXISTS options_trades (
                    order_id TEXT PRIMARY KEY,
                    ref_id TEXT,
                    symbol TEXT,
                    strategy TEXT,
                    option_type TEXT,
                    strike REAL,
                    expiration_date TEXT,
                    side TEXT,
                    position_effect TEXT,
                    quantity INTEGER,
                    limit_price REAL,
                    fill_price REAL,
                    direction TEXT,
                    premium_total REAL,
                    collateral_locked REAL,
                    pop REAL,
                    delta REAL,
                    iv REAL,
                    status TEXT,
                    created_at TEXT,
                    closed_at TEXT,
                    realized_pnl REAL,
                    instrument_id TEXT,
                    broker_order_id TEXT,
                    remaining_quantity INTEGER
                )
            """)
            existing_cols = {info[1] for info in c.execute("PRAGMA table_info(options_trades)").fetchall()}
            if "instrument_id" not in existing_cols:
                c.execute("ALTER TABLE options_trades ADD COLUMN instrument_id TEXT")
            if "broker_order_id" not in existing_cols:
                c.execute("ALTER TABLE options_trades ADD COLUMN broker_order_id TEXT")
            if "remaining_quantity" not in existing_cols:
                c.execute("ALTER TABLE options_trades ADD COLUMN remaining_quantity INTEGER")

            qty_val = int(trade_data.get("quantity") or 0)
            rem_qty = trade_data.get("remaining_quantity")
            if rem_qty is None:
                rem_qty = qty_val if str(trade_data.get("position_effect") or "open").lower() == "open" else 0
            broker_oid = trade_data.get("broker_order_id")
            if broker_oid is None:
                raw_oid = trade_data.get("order_id")
                if raw_oid and not str(raw_oid).startswith("unacked:"):
                    broker_oid = str(raw_oid)

            c.execute("""
                INSERT OR REPLACE INTO options_trades (
                    order_id, ref_id, symbol, strategy, option_type, strike,
                    expiration_date, side, position_effect, quantity, limit_price,
                    fill_price, direction, premium_total, collateral_locked,
                    pop, delta, iv, status, created_at, closed_at, realized_pnl,
                    instrument_id, broker_order_id, remaining_quantity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade_data.get("order_id"),
                trade_data.get("ref_id"),
                trade_data.get("symbol"),
                trade_data.get("strategy"),
                trade_data.get("option_type"),
                trade_data.get("strike"),
                trade_data.get("expiration_date"),
                trade_data.get("side"),
                trade_data.get("position_effect"),
                qty_val,
                trade_data.get("limit_price"),
                trade_data.get("fill_price"),
                trade_data.get("direction"),
                trade_data.get("premium_total"),
                trade_data.get("collateral_locked"),
                trade_data.get("pop"),
                trade_data.get("delta"),
                trade_data.get("iv"),
                trade_data.get("status"),
                trade_data.get("created_at"),
                trade_data.get("closed_at"),
                trade_data.get("realized_pnl"),
                trade_data.get("instrument_id"),
                broker_oid,
                int(rem_qty)
            ))
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to record option trade in DB: {e}")

def record_closing_fill(
    fill: dict,
    close_ref: str,
    sym: str,
    opt_type_val: str,
    strike_val: float,
    exp_date: str,
    close_side: str,
    close_dir: str,
    qty: Union[int, float],
    exit_price: float,
    avg_open: float,
    side: str,
    delta: float = 0.0,
    iv: float = 0.0,
    mult: float = 100.0,
    db_path: Optional[str] = None,
    instrument_id: Optional[str] = None
) -> dict:
    """
    Records an option closing fill and logs to options_trades in database.
    Calculates realized PnL without NameError and records valid UTC timestamps.
    """
    order_state = str(fill.get("state") or "submitted")
    broker_oid = fill.get("id") or fill.get("order_id")
    est_rpnl = round(((exit_price - avg_open) if side == "long" else (avg_open - exit_price)) * mult * int(qty), 2) if order_state == "filled" else 0.0
    now_iso = datetime.now(timezone.utc).isoformat()
    record = {
        "order_id": broker_oid or f"unacked:{close_ref}",
        "broker_order_id": broker_oid,
        "ref_id": fill.get("ref_id") or close_ref,
        "instrument_id": instrument_id,
        "symbol": sym,
        "strategy": "options_exit_harvest",
        "option_type": opt_type_val,
        "strike": strike_val,
        "expiration_date": exp_date,
        "side": close_side,
        "position_effect": "close",
        "quantity": int(qty),
        "limit_price": exit_price,
        "fill_price": exit_price,
        "direction": close_dir,
        "premium_total": round(exit_price * mult * int(qty), 2) * (1.0 if close_dir == "credit" else -1.0),
        "collateral_locked": 0.0,
        "pop": 1.0,
        "delta": float(delta or 0.0),
        "iv": float(iv or 0.0),
        "status": order_state,
        "created_at": now_iso,
        "closed_at": now_iso if order_state == "filled" else None,
        "realized_pnl": est_rpnl
    }
    record_option_trade(record, db_path=db_path)
    return record


def extract_broker_fill_price(fill_res: Optional[Dict[str, Any]], order_state: str) -> Optional[float]:
    """
    Extracts actual executed fill price from a broker order response ONLY when
    the order state is filled or partially_filled. NEVER returns limit price as fill_price.
    """
    if not isinstance(fill_res, dict):
        return None
    if str(order_state or "").lower() not in ("filled", "partially_filled"):
        return None
    for key in ("average_fill_price", "fill_price", "execution_price", "executed_price", "average_price"):
        val = fill_res.get(key)
        if val is not None:
            try:
                fval = float(val)
                if fval > 0.0:
                    return fval
            except (ValueError, TypeError):
                pass
    # Check per-leg executions if present
    legs = fill_res.get("legs")
    if isinstance(legs, list):
        total_px_qty = 0.0
        total_qty = 0.0
        for leg in legs:
            if not isinstance(leg, dict):
                continue
            execs = leg.get("executions")
            if isinstance(execs, list):
                for ex in execs:
                    if not isinstance(ex, dict):
                        continue
                    try:
                        p = float(ex.get("price") or 0.0)
                        q = float(ex.get("quantity") or 0.0)
                        if p > 0.0 and q > 0.0:
                            total_px_qty += p * q
                            total_qty += q
                    except (ValueError, TypeError):
                        pass
        if total_qty > 0.0:
            return round(total_px_qty / total_qty, 4)
    return None


def apply_option_close_fill_to_db(
    db_path: Optional[str],
    instrument_id: Optional[str],
    symbol: str,
    option_type: str,
    strike: float,
    expiration_date: str,
    closed_qty: int,
    order_state: str = "filled",
    closed_at_iso: Optional[str] = None,
) -> int:
    """
    Matches filled/partially_filled closing executions strictly against open lots by
    instrument_id (and option_type + remaining_quantity FIFO). NEVER closes lots on
    unfilled/cancelled/rejected orders and NEVER sweeps unrelated contracts sharing
    symbol/expiry/strike.
    Returns number of contracts matched and decremented.
    """
    state_norm = str(order_state or "").lower()
    if state_norm not in ("filled", "partially_filled"):
        return 0
    qty_to_close = int(closed_qty or 0)
    if qty_to_close <= 0:
        return 0

    target_db = db_path or DB_PATH
    now_iso = closed_at_iso or datetime.now(timezone.utc).isoformat()
    matched_total = 0

    with closing(sqlite3.connect(target_db, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        cols = {info[1] for info in conn.execute("PRAGMA table_info(options_trades)").fetchall()}
        if not cols:
            return 0
        if "instrument_id" not in cols:
            conn.execute("ALTER TABLE options_trades ADD COLUMN instrument_id TEXT")
        if "remaining_quantity" not in cols:
            conn.execute("ALTER TABLE options_trades ADD COLUMN remaining_quantity INTEGER")

        opt_type_norm = str(option_type or "").lower()
        open_lots = []
        if instrument_id:
            if opt_type_norm in ("call", "put"):
                open_lots = conn.execute(
                    """
                    SELECT ROWID, quantity, remaining_quantity
                    FROM options_trades
                    WHERE instrument_id = ?
                      AND LOWER(COALESCE(option_type, '')) = ?
                      AND position_effect = 'open'
                      AND closed_at IS NULL
                    ORDER BY ROWID ASC
                    """,
                    (str(instrument_id), opt_type_norm)
                ).fetchall()
            else:
                open_lots = conn.execute(
                    """
                    SELECT ROWID, quantity, remaining_quantity
                    FROM options_trades
                    WHERE instrument_id = ?
                      AND position_effect = 'open'
                      AND closed_at IS NULL
                    ORDER BY ROWID ASC
                    """,
                    (str(instrument_id),)
                ).fetchall()

        # Legacy fallback ONLY for pre-existing open rows that lack instrument_id;
        # still strictly requires exact symbol, expiration_date, option_type, and positive strike.
        if not open_lots and strike and float(strike) > 0.0 and opt_type_norm in ("call", "put"):
            open_lots = conn.execute(
                """
                SELECT ROWID, quantity, remaining_quantity
                FROM options_trades
                WHERE (instrument_id IS NULL OR instrument_id = '')
                  AND symbol = ?
                  AND expiration_date = ?
                  AND LOWER(COALESCE(option_type, '')) = ?
                  AND strike IS NOT NULL
                  AND ABS(strike - ?) < 1e-4
                  AND position_effect = 'open'
                  AND closed_at IS NULL
                ORDER BY ROWID ASC
                """,
                (symbol, expiration_date, opt_type_norm, float(strike))
            ).fetchall()

        for rowid, qty_col, rem_col in open_lots:
            if qty_to_close <= 0:
                break
            lot_rem = int(rem_col) if rem_col is not None else int(qty_col or 0)
            if lot_rem <= 0:
                continue
            consume = min(lot_rem, qty_to_close)
            new_rem = lot_rem - consume
            if new_rem <= 0:
                conn.execute(
                    "UPDATE options_trades SET remaining_quantity = 0, closed_at = ? WHERE ROWID = ?",
                    (now_iso, rowid)
                )
            else:
                conn.execute(
                    "UPDATE options_trades SET remaining_quantity = ? WHERE ROWID = ?",
                    (new_rem, rowid)
                )
            qty_to_close -= consume
            matched_total += consume

        conn.commit()
    return matched_total


OPTION_CONTRACT_MULTIPLIER = 100.0
OPTION_REG_FEE_PER_LEG = 0.03

TERMINAL_ORDER_STATES = frozenset({
    "filled", "cancelled", "canceled", "rejected", "failed", "expired", "voided"
})
TERMINAL_CANCEL_STATES = frozenset({
    "cancelled", "canceled", "rejected", "failed", "expired", "voided"
})
ADOPTED_ORDER_IDS: Set[str] = set()


def _safe_finite_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (ValueError, TypeError, OverflowError):
        return default
    if not math.isfinite(f):
        return default
    return f


def _extract_account_id(raw_acct: Any) -> Optional[str]:
    if raw_acct is None or isinstance(raw_acct, bool):
        return None
    s = str(raw_acct).strip()
    if not s:
        return None
    s_clean = s.rstrip("/")
    if "/accounts/" in s_clean:
        s_clean = s_clean.rsplit("/accounts/", 1)[-1].split("/", 1)[0].strip()
    return s_clean or None


def _is_authoritative_live_snapshot(
    snapshot_meta: Optional[Dict[str, Any]],
    expected_account: Optional[str] = None
) -> bool:
    """
    Returns True ONLY when snapshot_meta proves an authoritative, complete,
    account-scoped live_broker holdings snapshot with zero cross-account mismatch,
    zero truncation/errors, timestamp, and generation.
    """
    if not isinstance(snapshot_meta, dict):
        return False
    if snapshot_meta.get("authoritative") is not True:
        return False
    if snapshot_meta.get("complete") is not True:
        return False
    if str(snapshot_meta.get("source") or "") != "live_broker":
        return False
    if snapshot_meta.get("cross_account_mismatch") is True:
        return False
    if snapshot_meta.get("truncated") is True:
        return False
    if snapshot_meta.get("error"):
        return False
    reason = snapshot_meta.get("reason")
    if reason not in (None, "", "ok"):
        return False
    acct = _extract_account_id(snapshot_meta.get("account_number") or snapshot_meta.get("account"))
    if not acct:
        return False
    if expected_account:
        exp_acct = _extract_account_id(expected_account) or str(expected_account).strip()
        if acct != exp_acct:
            return False
    if not snapshot_meta.get("observed_at"):
        return False
    if snapshot_meta.get("generation") is None:
        return False
    return True


def _parse_iso_utc(ts_raw: Any) -> Optional[datetime]:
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


def _extract_quote_field(q_obj: Any, *names: str, default: Any = None) -> Any:
    if q_obj is None:
        return default
    is_dict = isinstance(q_obj, dict)
    for name in names:
        val = q_obj.get(name) if is_dict else getattr(q_obj, name, None)
        if val is not None:
            return val
    return default


def _extract_quote_contract_id(q_obj: Any) -> str:
    raw = _extract_quote_field(q_obj, "contract_id", "instrument_id", "option_id", default="")
    s = str(raw or "").strip()
    return "" if s.lower() in ("none", "null") else s


def select_and_validate_exit_quote(
    pos_id: str,
    q_batch: Any,
    max_quote_age_seconds: float = 120.0,
    now_utc: Optional[datetime] = None,
) -> tuple:
    """
    Matches an exit quote strictly by exact contract identity (contract_id / instrument_id / option_id)
    and enforces live provenance, freshness, finiteness, positivity, and uncrossed book (0 < bid <= ask).
    NEVER falls back to list index 0 or mismatched contract IDs!
    Returns (ok: bool, reason: str, quote_info: Optional[dict]).
    """
    target_id = str(pos_id or "").strip()
    if not target_id:
        return False, "missing_position_contract_id", None
    if not isinstance(q_batch, (list, tuple)) or not q_batch:
        return False, f"missing_exit_quotes:{target_id}", None

    matches = []
    for item in q_batch:
        if item is None:
            continue
        cid = _extract_quote_contract_id(item)
        if cid and cid == target_id:
            matches.append(item)

    if not matches:
        return False, f"contract_id_mismatch_or_missing:{target_id}", None
    if len(matches) > 1:
        # Reject ambiguous duplicate quotes unless every match agrees on bid/ask/timestamp
        sigs = set()
        for m in matches:
            sigs.add((
                _safe_finite_float(_extract_quote_field(m, "bid", "bid_price")),
                _safe_finite_float(_extract_quote_field(m, "ask", "ask_price")),
                str(_extract_quote_field(m, "observed_at", "updated_at", default="") or ""),
            ))
        if len(sigs) > 1:
            return False, f"ambiguous_duplicate_exit_quotes:{target_id}", None

    q_cand = matches[0]
    q_is_synth = _extract_quote_field(q_cand, "is_synthetic", default=None)
    if q_is_synth is True:
        return False, f"synthetic_exit_quote_rejected:{target_id}", None
    q_src = str(_extract_quote_field(q_cand, "quote_source", default="") or "").strip().lower()
    if q_src != "live_broker":
        return False, f"unverified_exit_quote_source:{target_id}:{q_src or 'missing'}", None

    bid = _safe_finite_float(_extract_quote_field(q_cand, "bid", "bid_price"))
    ask = _safe_finite_float(_extract_quote_field(q_cand, "ask", "ask_price"))
    if bid is None or ask is None:
        return False, f"non_finite_exit_quote:{target_id}", None
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        return False, f"invalid_or_crossed_exit_book:{target_id}:{bid}/{ask}", None

    raw_mark = _extract_quote_field(q_cand, "mark", "mark_price", "adjusted_mark_price")
    if raw_mark is not None:
        mark = _safe_finite_float(raw_mark)
        if mark is None or mark <= 0.0:
            return False, f"invalid_exit_quote_mark:{target_id}:{raw_mark!r}", None
    else:
        mark = round((bid + ask) / 2.0, 4)

    q_ts_raw = _extract_quote_field(q_cand, "observed_at", "updated_at")
    q_ts = _parse_iso_utc(q_ts_raw)
    if q_ts is None:
        return False, f"missing_exit_quote_timestamp:{target_id}", None

    now_dt = now_utc or datetime.now(timezone.utc)
    q_age = (now_dt - q_ts).total_seconds()
    if q_age > max_quote_age_seconds or q_age < -60.0:
        return False, f"stale_exit_quote_age:{target_id}:{q_age:.1f}s", None

    delta_val = _safe_finite_float(_extract_quote_field(q_cand, "delta"), 0.0) or 0.0
    iv_val = _safe_finite_float(_extract_quote_field(q_cand, "implied_volatility", "iv"), 0.0) or 0.0
    return True, "ok", {
        "quote": q_cand,
        "contract_id": target_id,
        "bid": bid,
        "ask": ask,
        "mark": mark,
        "delta": delta_val,
        "iv": iv_val,
        "observed_at": q_ts.isoformat(),
        "age_seconds": q_age,
    }


def load_runner_owned_order_identifiers(db_path: Optional[str] = None) -> tuple:
    """
    Loads runner-recorded option order IDs and ref_ids from options_trades so
    order reconciliation ONLY manages TTL/cancellations for runner-owned orders
    (or explicitly adopted orders) and NEVER cancels external orders.
    """
    target_db = Path(db_path) if db_path else Path(DB_PATH)
    owned_order_ids: Set[str] = set()
    owned_ref_ids: Set[str] = set()
    if not target_db.exists():
        return owned_order_ids, owned_ref_ids
    try:
        with closing(sqlite3.connect(f"file:{target_db.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "options_trades" not in tables:
                return owned_order_ids, owned_ref_ids
            cols = {r[1] for r in conn.execute("PRAGMA table_info(options_trades)").fetchall()}
            select_cols = [c for c in ("order_id", "broker_order_id", "ref_id") if c in cols]
            if not select_cols:
                return owned_order_ids, owned_ref_ids
            rows = conn.execute(f"SELECT {', '.join(select_cols)} FROM options_trades").fetchall()
            for row in rows:
                row_map = dict(zip(select_cols, row))
                oid = str(row_map.get("order_id") or "").strip()
                boid = str(row_map.get("broker_order_id") or "").strip()
                rid = str(row_map.get("ref_id") or "").strip()
                if oid:
                    if oid.startswith("unacked:"):
                        unacked_ref = oid.split("unacked:", 1)[1].strip()
                        if unacked_ref:
                            owned_ref_ids.add(unacked_ref)
                    else:
                        owned_order_ids.add(oid)
                if boid:
                    owned_order_ids.add(boid)
                if rid:
                    owned_ref_ids.add(rid)
    except Exception as e:
        logger.debug("Could not load runner-owned order identifiers from %s: %s", target_db, e)
    return owned_order_ids, owned_ref_ids


def compute_order_remaining_quantity(order: Dict[str, Any]) -> Dict[str, float]:
    """
    Computes remaining open quantity independently of partial fills (processed_quantity > 0).
    """
    if not isinstance(order, dict):
        return {"total_quantity": 0.0, "processed_quantity": 0.0, "remaining_quantity": 0.0}
    total_qty = max(0.0, _safe_finite_float(order.get("quantity"), 0.0) or 0.0)
    raw_proc = (
        order.get("processed_quantity")
        if order.get("processed_quantity") is not None
        else (
            order.get("filled_quantity")
            if order.get("filled_quantity") is not None
            else order.get("cumulative_quantity")
        )
    )
    processed_qty = max(0.0, _safe_finite_float(raw_proc, 0.0) or 0.0)
    raw_rem = (
        order.get("remaining_quantity")
        if order.get("remaining_quantity") is not None
        else order.get("pending_quantity")
    )
    explicit_rem = _safe_finite_float(raw_rem, None)
    if total_qty > 0.0:
        computed_rem = max(0.0, round(total_qty - processed_qty, 6))
        if explicit_rem is not None and explicit_rem >= 0.0:
            remaining_qty = min(computed_rem, round(explicit_rem, 6))
        else:
            remaining_qty = computed_rem
    elif explicit_rem is not None and explicit_rem >= 0.0:
        remaining_qty = round(explicit_rem, 6)
    else:
        remaining_qty = 0.0
    return {
        "total_quantity": total_qty,
        "processed_quantity": processed_qty,
        "remaining_quantity": remaining_qty,
    }


def _extract_cancel_response_state(cancel_res: Any) -> str:
    if not isinstance(cancel_res, dict):
        return "unknown"
    nested = cancel_res.get("order") if isinstance(cancel_res.get("order"), dict) else {}
    raw_state = (
        cancel_res.get("state")
        or cancel_res.get("status")
        or nested.get("state")
        or nested.get("status")
        or ""
    )
    s = str(raw_state).strip().lower()
    return s or "unknown"


def reconcile_resting_orders(
    all_orders: Any,
    bridge: Any,
    account_number: str = ACCOUNT_NUMBER,
    db_path: Optional[str] = None,
    adopted_order_ids: Optional[Set[str]] = None,
    ttl_minutes: float = 20.0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Reconciles outstanding option orders enforcing ownership/adoption, remaining-quantity
    tracking across partial fills, and terminal cancellation acknowledgment:
    - NEVER cancels an external/unowned order unless it matches a runner-recorded
      order_id/ref_id OR is explicitly listed in adopted_order_ids.
    - Tracks remaining open quantity independently of processed_quantity > 0.
    - When cancel_order returns a non-terminal state (pending_cancel, cancel_requested,
      queued, confirmed, unknown, etc.) or raises, KEEPS the order in open_orders,
      open_order_symbols, and blocked_symbols until confirmed terminal cancellation!
    """
    acct_norm = _extract_account_id(account_number) or str(account_number or "").strip()
    owned_order_ids, owned_ref_ids = load_runner_owned_order_identifiers(db_path=db_path)

    adopted_set: Set[str] = {str(x).strip() for x in ADOPTED_ORDER_IDS if str(x).strip()}
    env_adopted = os.environ.get("OPTIONS_ADOPTED_ORDER_IDS", "")
    if env_adopted:
        adopted_set.update(x.strip() for x in env_adopted.split(",") if x.strip())
    if adopted_order_ids:
        adopted_set.update(str(x).strip() for x in adopted_order_ids if str(x).strip())

    now_dt = now_utc or datetime.now(timezone.utc)
    open_orders: List[Dict[str, Any]] = []
    open_order_symbols: Set[str] = set()
    partially_filled_symbols: Set[str] = set()
    canceled_order_ids: List[str] = []
    pending_cancel_order_ids: List[str] = []
    skipped_external_order_ids: List[str] = []

    for ro in (all_orders or []):
        if not isinstance(ro, dict):
            continue
        state = str(ro.get("state") or "unknown").strip().lower()
        if state in TERMINAL_ORDER_STATES:
            continue

        r_id = str(ro.get("id") or ro.get("order_id") or "").strip()
        r_ref = str(ro.get("ref_id") or "").strip()
        r_sym = str(ro.get("chain_symbol") or ro.get("symbol") or "").strip().upper()
        r_px = _safe_finite_float(ro.get("price"), 0.0) or 0.0
        r_strat = ro.get("opening_strategy") or ro.get("closing_strategy") or ro.get("type")

        row_acct_raw = ro.get("account_number") if ro.get("account_number") is not None else ro.get("account")
        row_acct = _extract_account_id(row_acct_raw)
        is_foreign_acct = bool(row_acct and acct_norm and row_acct != acct_norm)

        qty_info = compute_order_remaining_quantity(ro)
        processed_qty = qty_info["processed_quantity"]
        remaining_qty = qty_info["remaining_quantity"]

        is_runner_owned = (not is_foreign_acct) and (
            (bool(r_id) and r_id in owned_order_ids)
            or (bool(r_ref) and r_ref in owned_ref_ids)
        )
        is_adopted = (not is_foreign_acct) and (
            (bool(r_id) and r_id in adopted_set)
            or (bool(r_ref) and r_ref in adopted_set)
        )
        can_manage_ttl = is_runner_owned or is_adopted
        ownership = "owned" if is_runner_owned else ("adopted" if is_adopted else "external")

        order_view = dict(ro)
        order_view["state"] = state
        order_view["processed_quantity"] = processed_qty
        order_view["remaining_quantity"] = remaining_qty
        order_view["ownership"] = ownership

        created_dt = _parse_iso_utc(ro.get("created_at"))
        age_mins = (now_dt - created_dt).total_seconds() / 60.0 if created_dt is not None else 0.0

        if not can_manage_ttl:
            if r_id:
                skipped_external_order_ids.append(r_id)
            open_orders.append(order_view)
            if r_sym:
                open_order_symbols.add(r_sym)
            logger.info(
                "Preserving external/unowned resting order [%s] ID=%s (state=%s, processed=%s, remaining=%s, age=%.1fm); never cancelling unowned orders.",
                r_sym, r_id, state, processed_qty, remaining_qty, age_mins,
            )
            continue

        if state in ("pending_cancel", "cancel_requested"):
            if r_id:
                pending_cancel_order_ids.append(r_id)
            open_orders.append(order_view)
            if r_sym:
                open_order_symbols.add(r_sym)
            logger.info(
                "Resting order [%s] ID=%s already in non-terminal cancel state=%s; keeping active in duplicate checks.",
                r_sym, r_id, state,
            )
            continue

        if created_dt is not None and age_mins > float(ttl_minutes) and remaining_qty > 0.0 and r_id:
            print(
                f"    -> Stale {ownership.upper()} Resting Order [{r_sym}] ID: {r_id} is {age_mins:.1f}m old "
                f"(processed={processed_qty}, remaining={remaining_qty}). Requesting cancel."
            )
            try:
                cancel_res = bridge.cancel_order(r_id, account_number)
                cancel_state = _extract_cancel_response_state(cancel_res)
            except Exception as e_cancel:
                logger.warning(f"Cancel request failed for [{r_sym}] ID={r_id}: {e_cancel}; retaining in active checks.")
                cancel_state = "unknown"

            if cancel_state in TERMINAL_CANCEL_STATES:
                canceled_order_ids.append(r_id)
                if processed_qty > 0.0 and r_sym:
                    # Partial fill already executed; block duplicate entries on this symbol for remainder of cycle
                    partially_filled_symbols.add(r_sym)
                logger.info(
                    "Confirmed terminal cancellation for %s order [%s] ID=%s (state=%s, processed=%s).",
                    ownership, r_sym, r_id, cancel_state, processed_qty,
                )
            else:
                # Non-terminal state (e.g. pending_cancel / cancel_requested / queued / confirmed / unknown):
                # MUST stay in open_orders and open_order_symbols until broker confirms terminal cancel!
                order_view["state"] = cancel_state if cancel_state != "unknown" else "pending_cancel"
                pending_cancel_order_ids.append(r_id)
                open_orders.append(order_view)
                if r_sym:
                    open_order_symbols.add(r_sym)
                logger.warning(
                    "Cancel for %s order [%s] ID=%s returned non-terminal state='%s'; keeping in active duplicate checks.",
                    ownership, r_sym, r_id, cancel_state,
                )
            continue

        open_orders.append(order_view)
        if r_sym:
            open_order_symbols.add(r_sym)
        print(
            f"    -> Resting Order [{r_sym}] ID: {r_id} | Ownership: {ownership} | Strategy: {r_strat} | "
            f"Limit: ${r_px:.2f} | State: {state} | Processed/Rem: {processed_qty}/{remaining_qty}"
        )

    return {
        "open_orders": open_orders,
        "open_order_symbols": open_order_symbols,
        "blocked_symbols": open_order_symbols | partially_filled_symbols,
        "canceled_order_ids": canceled_order_ids,
        "pending_cancel_order_ids": pending_cancel_order_ids,
        "skipped_external_order_ids": skipped_external_order_ids,
        "partially_filled_symbols": partially_filled_symbols,
    }


def evaluate_option_position_exit(
    side: str,
    avg_open: float,
    bid: float,
    ask: float,
    mark: float,
    prev_hwm: float,
    dte_days: int,
    exp_date: str,
    now_et: datetime,
    calib_opt_tp: float = 35.0,
    calib_opt_dip: float = 12.0,
    calib_opt_sl: float = 30.0,
    disable_low_premium_stop_widening: bool = False,
    disable_open_bell_hwm_cooldown: bool = False,
) -> Dict[str, Any]:
    """
    Computes side-specific executable exit marks, P&L %, stop/TP levels, and exit triggers
    for BOTH long and short option positions:
    - Long option: sell-to-close reference is `bid`; pnl_pct = (bid - entry) / entry.
    - Short option: buy-to-close reference is `ask`; pnl_pct = (entry - ask) / entry.
    Protective hard stop is enabled for BOTH longs AND shorts.
    Rejects non-finite, non-positive, or crossed bid/ask quotes (never triggers exits on invalid quotes).
    """
    side_norm = str(side or "long").lower()
    is_short = side_norm in ("short", "sell")

    bid_f = _safe_finite_float(bid)
    ask_f = _safe_finite_float(ask)
    mark_f = _safe_finite_float(mark)
    avg_open_f = _safe_finite_float(avg_open, 0.0) or 0.0
    prev_hwm_f = _safe_finite_float(prev_hwm, avg_open_f) or avg_open_f

    if bid_f is None or ask_f is None or mark_f is None or bid_f <= 0.0 or ask_f <= 0.0 or ask_f < bid_f or mark_f <= 0.0:
        eff_stop_fb = round(avg_open_f * (1.0 + calib_opt_sl / 100.0), 2) if is_short else round(avg_open_f * (1.0 - calib_opt_sl / 100.0), 2)
        eff_tp_fb = round(max(0.01, avg_open_f * (1.0 - calib_opt_tp / 100.0)), 2) if is_short else round(avg_open_f * (1.0 + calib_opt_tp / 100.0), 2)
        return {
            "quote_valid": False,
            "is_short": is_short,
            "exec_mark": 0.0,
            "mid_mark": 0.0,
            "mark_pnl_pct": 0.0,
            "exec_pnl_pct": 0.0,
            "mid_pnl_pct": 0.0,
            "spread_fraction": 1.0,
            "spread_ok": False,
            "hwm": prev_hwm_f if prev_hwm_f > 0 else avg_open_f,
            "eff_stop": eff_stop_fb,
            "eff_tp": eff_tp_fb,
            "target_pct": calib_opt_tp,
            "exit_reason": None,
            "exit_price": 0.0,
            "close_side": "buy" if is_short else "sell",
            "close_dir": "debit" if is_short else "credit",
        }

    bid, ask, mark, avg_open, prev_hwm = bid_f, ask_f, mark_f, avg_open_f, prev_hwm_f

    target_pct = round(calib_opt_tp * (30.0 / 35.0), 1) if dte_days <= 7 else round(calib_opt_tp * (38.0 / 35.0), 1)
    eff_calib_opt_sl = (
        max(calib_opt_sl, min(35.0, round((0.12 / avg_open) * 100.0, 2)))
        if (0 < avg_open < 0.75 and not disable_low_premium_stop_widening)
        else calib_opt_sl
    )
    dip_mult = round(1.0 - (calib_opt_dip / 100.0), 4)
    sl_mult = round(1.0 - (eff_calib_opt_sl / 100.0), 4)

    mid_mark = round((bid + ask) / 2.0, 4) if (bid > 0 and ask >= bid) else mark
    spread_fraction = round((ask - bid) / max(mark, 0.01), 4) if (bid > 0 and ask >= bid and mark > 0) else 1.0
    spread_ok = (spread_fraction <= 0.35) if (bid > 0 and ask >= bid) else False
    ratchet_spread_ok = (spread_fraction <= 0.25) if (bid > 0 and ask >= bid) else True

    if is_short:
        exec_mark = ask if ask > 0 else mark
        mark_pnl_pct = ((avg_open - mark) / avg_open * 100.0) if avg_open > 0 else 0.0
        exec_pnl_pct = round(((avg_open - exec_mark) / avg_open * 100.0), 4) if avg_open > 0 else 0.0
        mid_pnl_pct = round(((avg_open - mid_mark) / avg_open * 100.0), 4) if avg_open > 0 else 0.0
        hwm = prev_hwm if prev_hwm > 0 else avg_open
        eff_stop = round(avg_open * (1.0 + eff_calib_opt_sl / 100.0), 2)
        eff_tp = round(max(0.01, avg_open * (1.0 - target_pct / 100.0)), 2)
    else:
        exec_mark = bid if bid > 0 else mark
        mark_pnl_pct = ((mark - avg_open) / avg_open * 100.0) if avg_open > 0 else 0.0
        exec_pnl_pct = round(((exec_mark - avg_open) / avg_open * 100.0), 4) if avg_open > 0 else 0.0
        mid_pnl_pct = round(((mid_mark - avg_open) / avg_open * 100.0), 4) if avg_open > 0 else 0.0
        hwm_ref = mark if (bid > 0 and spread_fraction <= 0.08) else (bid if (bid > 0 and spread_fraction <= 0.25) else avg_open)
        hwm = max(prev_hwm, hwm_ref, avg_open)
        if hwm >= avg_open * 1.50:
            eff_stop = round(max(avg_open * 1.32, hwm * dip_mult), 2)
        elif hwm >= avg_open * 1.35:
            eff_stop = round(max(avg_open * 1.22, hwm * dip_mult), 2)
        elif hwm >= avg_open * 1.25:
            eff_stop = round(max(avg_open * 1.12, hwm * dip_mult), 2)
        elif hwm >= avg_open * 1.15:
            eff_stop = round(max(avg_open * 1.04, hwm * dip_mult), 2)
        elif hwm >= avg_open * 1.10:
            eff_stop = round(max(avg_open * 1.01, hwm * dip_mult), 2)
        else:
            eff_stop = round(avg_open * sl_mult, 2)
        eff_tp = round(avg_open * (1.0 + target_pct / 100.0), 2)

    cutoff_hour, cutoff_min = 15, 0
    try:
        from trading_control.calendar import get_nyse_early_close_time
        ec_t = get_nyse_early_close_time(now_et.date())
        if ec_t is not None:
            cutoff_hour, cutoff_min = max(0, ec_t.hour - 1), ec_t.minute
    except Exception:
        pass
    is_0dte_cutoff = bool(
        exp_date
        and exp_date <= now_et.strftime("%Y-%m-%d")
        and (now_et.hour > cutoff_hour or (now_et.hour == cutoff_hour and now_et.minute >= cutoff_min))
    )
    is_opening_bell_cooldown = bool(
        dte_days > 0
        and now_et.hour == 9
        and 30 <= now_et.minute < 35
        and (not disable_open_bell_hwm_cooldown or spread_fraction > 0.08)
    )
    is_hwm_trail_hit = (
        (not is_short)
        and not is_opening_bell_cooldown
        and ratchet_spread_ok
        and exec_mark > avg_open
        and mid_mark <= max(eff_stop + 0.01, hwm * (1.0 - 0.50 * (calib_opt_dip / 100.0)))
        and (
            (hwm >= avg_open * 1.50 and exec_mark <= max(avg_open * 1.32, hwm * dip_mult))
            or (hwm >= avg_open * 1.35 and exec_mark <= max(avg_open * 1.22, hwm * dip_mult))
            or (hwm >= avg_open * 1.25 and exec_mark <= max(avg_open * 1.12, hwm * dip_mult))
            or (hwm >= avg_open * 1.15 and exec_mark <= max(avg_open * 1.04, hwm * dip_mult))
            or (hwm >= avg_open * 1.10 and exec_mark <= max(avg_open * 1.01, hwm * dip_mult))
        )
    )

    exit_reason = None
    exit_price = max(0.01, round(exec_mark, 2))
    if is_0dte_cutoff:
        exit_reason = f"0-DTE 3:00 PM EDT Expiration Defense ({exp_date})"
        exit_price = max(0.01, round(exec_mark * (1.05 if is_short else 0.95), 2))
    elif exec_pnl_pct >= target_pct or is_hwm_trail_hit:
        exit_reason = f"Calibrated Rapid Take-Profit / HWM Dip Trail ({exec_pnl_pct:+.2f}%, HWM=${hwm:.2f}, Target=+{target_pct:.0f}%, DipExit={calib_opt_dip:.1f}%)"
    elif (
        not is_opening_bell_cooldown
        and exec_pnl_pct <= -eff_calib_opt_sl
        and mid_pnl_pct <= -(eff_calib_opt_sl * 0.85)
        and spread_ok
    ):
        exit_reason = f"Calibrated Protective Hard Stop ({exec_pnl_pct:+.2f}% <= -{eff_calib_opt_sl:.1f}%)"

    return {
        "quote_valid": True,
        "is_short": is_short,
        "exec_mark": exec_mark,
        "mid_mark": mid_mark,
        "mark_pnl_pct": mark_pnl_pct,
        "exec_pnl_pct": exec_pnl_pct,
        "mid_pnl_pct": mid_pnl_pct,
        "spread_fraction": spread_fraction,
        "spread_ok": spread_ok,
        "hwm": hwm,
        "eff_stop": eff_stop,
        "eff_tp": eff_tp,
        "eff_calib_opt_sl": eff_calib_opt_sl,
        "is_opening_bell_cooldown": is_opening_bell_cooldown,
        "target_pct": target_pct,
        "exit_reason": exit_reason,
        "exit_price": exit_price,
        "close_side": "buy" if is_short else "sell",
        "close_dir": "debit" if is_short else "credit",
    }


def validate_live_candidate_for_execution(
    cand: Dict[str, Any],
    bridge: Any,
    max_quote_age_seconds: float = 120.0,
    max_leg_skew_seconds: float = 30.0,
    now_utc: Optional[datetime] = None,
) -> tuple:
    """
    Final live order-boundary gate verifying live provenance on BOTH option leg(s)
    and underlying quote:
    - Bridge is live & connected
    - Candidate is NOT synthetic/imputed
    - All required contract legs exist
    - Fresh, contemporaneous, finite live option quote(s) with exact matching contract_id,
      positive uncrossed bid/ask (0 < bid <= ask), not is_synthetic, verified live quote_source
    - Fresh live underlying quote with finite positive spot, not is_synthetic, verified live quote_source
    Returns (ok: bool, reason: str, refreshed_quotes: Optional[dict]).
    """
    if not isinstance(cand, dict):
        return False, "invalid_candidate", None
    if getattr(bridge, "is_live", False) is not True:
        return False, "bridge_disconnected_or_not_live", None
    if str(getattr(bridge, "active_mode", "live") or "live").lower() != "live":
        return False, "bridge_not_in_live_mode", None

    # Candidate-level provenance check
    if cand.get("is_synthetic") is True or cand.get("underlying_is_synthetic") is True:
        return False, "synthetic_candidate_rejected", None
    cand_q_src = str(cand.get("quote_source") or "").lower()
    if cand_q_src in ("synthetic_feed", "imputed_bs", "paper", "sim", "simulated", "error"):
        return False, f"non_live_candidate_quote_source:{cand_q_src}", None

    sym = str(cand.get("symbol") or cand.get("ticker") or "").upper()
    if not sym:
        return False, "missing_symbol", None

    # Gather all leg option IDs (must have >= 1 and zero missing legs)
    raw_legs = cand.get("legs")
    leg_ids: List[str] = []
    if isinstance(raw_legs, list) and raw_legs:
        for leg in raw_legs:
            lid = leg.get("option_id") or leg.get("instrument_id") if isinstance(leg, dict) else getattr(leg, "option_id", None)
            if not lid or not str(lid).strip():
                return False, "missing_leg_contract_id", None
            leg_ids.append(str(lid).strip())
    else:
        cid = cand.get("contract_id")
        if not cid or not str(cid).strip():
            return False, "missing_contract_id", None
        leg_ids = [str(cid).strip()]

    now_dt = now_utc or datetime.now(timezone.utc)

    # 1. Independently verify fresh live underlying quote
    try:
        eq_q = bridge.get_equity_quote(sym)
    except Exception as e:
        return False, f"live_underlying_quote_failed:{e}", None
    if not isinstance(eq_q, dict):
        return False, "missing_live_underlying_quote", None
    if eq_q.get("is_synthetic") is True:
        return False, "synthetic_underlying_quote_rejected", None
    eq_src = str(eq_q.get("quote_source") or "").lower()
    if eq_src != "live_broker":
        return False, f"unverified_underlying_quote_source:{eq_src or 'missing'}", None
    eq_spot = _safe_finite_float(eq_q.get("last_trade_price") if eq_q.get("last_trade_price") is not None else eq_q.get("spot"))
    if eq_spot is None or eq_spot <= 0.0:
        return False, "non_positive_underlying_spot", None
    eq_ts = _parse_iso_utc(eq_q.get("observed_at") or eq_q.get("updated_at"))
    if eq_ts is None:
        return False, "missing_underlying_quote_timestamp", None
    eq_age = (now_dt - eq_ts).total_seconds()
    if eq_age > max_quote_age_seconds or eq_age < -60.0:
        return False, f"stale_underlying_quote_age:{eq_age:.1f}s", None

    # 2. Independently verify fresh, finite, uncrossed, contemporaneous live option quotes for EVERY leg
    try:
        refreshed_list = bridge.get_quotes(leg_ids)
    except Exception as e:
        return False, f"live_option_quotes_failed:{e}", None
    if not refreshed_list:
        return False, "missing_live_option_quotes", None

    refreshed_map: Dict[str, Any] = {}
    for q_obj in refreshed_list:
        qid = _extract_quote_contract_id(q_obj)
        if qid:
            if qid in refreshed_map:
                # Detect conflicting duplicate quote objects for the same contract
                prev_q = refreshed_map[qid]
                if (
                    _safe_finite_float(_extract_quote_field(prev_q, "bid", "bid_price"))
                    != _safe_finite_float(_extract_quote_field(q_obj, "bid", "bid_price"))
                    or _safe_finite_float(_extract_quote_field(prev_q, "ask", "ask_price"))
                    != _safe_finite_float(_extract_quote_field(q_obj, "ask", "ask_price"))
                ):
                    return False, f"conflicting_duplicate_leg_quote:{qid}", None
            refreshed_map[qid] = q_obj

    leg_timestamps: Dict[str, datetime] = {}
    leg_books: Dict[str, Dict[str, float]] = {}
    for lid in leg_ids:
        q_obj = refreshed_map.get(lid)
        if q_obj is None:
            return False, f"missing_live_quote_for_leg:{lid}", None
        q_synth = _extract_quote_field(q_obj, "is_synthetic", default=None)
        if q_synth is True:
            return False, f"synthetic_option_quote_rejected:{lid}", None
        q_src = str(_extract_quote_field(q_obj, "quote_source", default="") or "").lower()
        if q_src != "live_broker":
            return False, f"unverified_option_quote_source:{q_src or 'missing'}", None
        q_bid = _safe_finite_float(_extract_quote_field(q_obj, "bid", "bid_price"))
        q_ask = _safe_finite_float(_extract_quote_field(q_obj, "ask", "ask_price"))
        if q_bid is None or q_ask is None:
            return False, f"non_finite_option_quote:{lid}", None
        if q_bid <= 0.0 or q_ask <= 0.0 or q_ask < q_bid:
            return False, f"invalid_or_crossed_book:{lid}:{q_bid}/{q_ask}", None
        raw_mark = _extract_quote_field(q_obj, "mark", "mark_price", "adjusted_mark_price")
        if raw_mark is not None:
            q_mark = _safe_finite_float(raw_mark)
            if q_mark is None or q_mark <= 0.0:
                return False, f"invalid_option_quote_mark:{lid}:{raw_mark!r}", None
        else:
            q_mark = round((q_bid + q_ask) / 2.0, 4)
        q_ts_raw = _extract_quote_field(q_obj, "observed_at", "updated_at")
        q_ts = _parse_iso_utc(q_ts_raw)
        if q_ts is None:
            return False, f"missing_option_quote_timestamp:{lid}", None
        q_age = (now_dt - q_ts).total_seconds()
        if q_age > max_quote_age_seconds or q_age < -60.0:
            return False, f"stale_option_quote_age:{lid}:{q_age:.1f}s", None
        leg_timestamps[lid] = q_ts
        leg_books[lid] = {"bid": q_bid, "ask": q_ask, "mark": q_mark}

    if len(leg_timestamps) > 1:
        ts_vals = list(leg_timestamps.values())
        leg_skew = (max(ts_vals) - min(ts_vals)).total_seconds()
        if leg_skew > float(max_leg_skew_seconds):
            return False, f"non_contemporaneous_leg_quotes:{leg_skew:.1f}s", None

    primary_book = leg_books[leg_ids[0]]
    return True, "ok", {
        "spot": eq_spot,
        "bid": primary_book["bid"],
        "ask": primary_book["ask"],
        "mark": primary_book["mark"],
        "leg_quotes": refreshed_map,
        "leg_books": leg_books,
        "leg_timestamps": {k: v.isoformat() for k, v in leg_timestamps.items()},
        "underlying_quote": eq_q,
    }


def _resolve_leg_book_quote(
    option_id: str,
    leg_quotes: Optional[Dict[str, Any]],
    cand: Dict[str, Any],
    leg_raw: Any = None,
    allow_top_level_fallback: bool = False,
) -> tuple:
    """
    Resolves finite, positive, uncrossed (bid, ask, mark) for an exact option_id.
    For multi-leg structures, allow_top_level_fallback MUST be False so leg quotes
    can NEVER collapse onto a single top-level candidate bid/ask.
    """
    q_obj = None
    if isinstance(leg_quotes, dict) and option_id in leg_quotes:
        q_obj = leg_quotes[option_id]
    elif isinstance(cand.get("leg_quotes"), dict) and option_id in cand["leg_quotes"]:
        q_obj = cand["leg_quotes"][option_id]
    elif isinstance(leg_raw, dict) and (
        leg_raw.get("bid") is not None
        or leg_raw.get("bid_price") is not None
        or isinstance(leg_raw.get("quote"), dict)
    ):
        q_obj = leg_raw.get("quote") if isinstance(leg_raw.get("quote"), dict) else leg_raw
    elif allow_top_level_fallback:
        q_obj = cand

    if q_obj is None:
        raise ValueError(f"Missing refreshed quote for contract leg '{option_id}'")

    # If quote object itself carries an explicit contract ID, enforce exact identity!
    q_cid = _extract_quote_contract_id(q_obj)
    if q_cid and option_id and q_cid != option_id:
        raise ValueError(f"Quote contract ID mismatch: expected '{option_id}', got '{q_cid}'")

    q_bid = _safe_finite_float(_extract_quote_field(q_obj, "bid", "bid_price"))
    q_ask = _safe_finite_float(_extract_quote_field(q_obj, "ask", "ask_price"))
    if q_bid is None or q_ask is None:
        raise ValueError(f"Non-finite bid/ask quote for leg '{option_id}'")
    if q_bid <= 0.0 or q_ask <= 0.0 or q_ask < q_bid:
        raise ValueError(f"Invalid or crossed book for leg '{option_id}': bid={q_bid}, ask={q_ask}")

    raw_mark = _extract_quote_field(q_obj, "mark", "mark_price", "adjusted_mark_price")
    if raw_mark is not None:
        q_mark = _safe_finite_float(raw_mark)
        if q_mark is None or q_mark <= 0.0:
            raise ValueError(f"Invalid mark for leg '{option_id}': {raw_mark!r}")
    else:
        q_mark = round((q_bid + q_ask) / 2.0, 4)

    return q_bid, q_ask, q_mark


def _infer_spread_width(cand: Dict[str, Any], reviewed_legs: Any) -> Optional[float]:
    explicit_w = _safe_finite_float(cand.get("spread_width"), None)
    if explicit_w is not None and explicit_w > 0.0:
        return round(explicit_w, 4)
    k1 = _safe_finite_float(cand.get("strike") if cand.get("strike") is not None else cand.get("strike_price"), None)
    k2 = _safe_finite_float(cand.get("secondary_strike"), None)
    if k1 is not None and k2 is not None and abs(k1 - k2) > 0.0:
        return round(abs(k1 - k2), 4)
    if isinstance(reviewed_legs, list) and len(reviewed_legs) >= 2:
        strikes = []
        for lg in reviewed_legs:
            k = _safe_finite_float(
                lg.get("strike") if isinstance(lg, dict) and lg.get("strike") is not None else (
                    lg.get("strike_price") if isinstance(lg, dict) else getattr(lg, "strike_price", None)
                ),
                None,
            )
            if k is not None and k > 0.0:
                strikes.append(k)
        if len(strikes) >= 2:
            w = abs(max(strikes) - min(strikes))
            if w > 0.0:
                return round(w, 4)
    return None


def build_option_order_from_candidate(
    cand: Dict[str, Any],
    equity_shares: float = 0.0,
    account_number: str = ACCOUNT_NUMBER,
    leg_quotes: Optional[Dict[str, Any]] = None,
    available_buying_power: Optional[float] = None,
    fee_per_leg: float = OPTION_REG_FEE_PER_LEG,
) -> Dict[str, Any]:
    """
    Constructs broker OptionOrderPayload preserving the reviewed strategy's exact
    leg direction, signed delta exposure, and collateral requirements, while
    recomputing executable debit/credit, fees, max_profit, max_loss, collateral,
    EV, quantity, and buying-power sufficiency from matched, finite, uncrossed
    contemporaneous leg quotes immediately before dispatch:
    - Single-leg debit buy: exec_price = refreshed_ask; required_debit = ask * 100 * qty + fees
    - Single-leg credit sell: exec_price = refreshed_bid
    - Multi-leg credit spread: natural_credit = sum(+sell_bid - buy_ask); NEVER books short-leg bid alone!
    - Multi-leg debit spread: natural_debit = sum(+buy_ask - sell_bid)
    - wheel_csp: sell_to_open put (credit), signed_opt_delta = +|delta|
    - wheel_cc: sell_to_open call (credit), signed_opt_delta = -|delta|, requires equity_shares >= 100 * qty!
    - momentum_call / long_call: buy_to_open call (debit), signed_opt_delta = +|delta|
    - momentum_put / long_put / protective_put: buy_to_open put (debit), signed_opt_delta = -|delta|
    """
    strat_name = str(cand.get("strategy_name") or cand.get("strategy_type") or "").lower()
    sym = str(cand.get("symbol") or cand.get("ticker") or "").upper()
    opt_type = str(cand.get("option_type") or cand.get("type") or "").lower()
    cid = str(cand.get("contract_id") or "").strip()
    raw_delta = _safe_finite_float(
        cand.get("delta"),
        -0.30 if opt_type == "put" else 0.30,
    )
    if raw_delta is None:
        raw_delta = -0.30 if opt_type == "put" else 0.30

    raw_qty = cand.get("quantity")
    try:
        qty = int(raw_qty) if raw_qty is not None else 1
    except (ValueError, TypeError):
        raise ValueError(f"Invalid order quantity: {raw_qty!r}")
    if qty < 1:
        raise ValueError(f"Order quantity must be >= 1, got {qty}")

    fee_rate = _safe_finite_float(fee_per_leg, OPTION_REG_FEE_PER_LEG)
    if fee_rate is None or fee_rate < 0.0:
        raise ValueError(f"Invalid fee_per_leg: {fee_per_leg!r}")

    reviewed_legs = cand.get("legs")
    is_multi_leg = isinstance(reviewed_legs, list) and len(reviewed_legs) > 1
    reviewed_side = None
    if isinstance(reviewed_legs, list) and len(reviewed_legs) == 1:
        leg0 = reviewed_legs[0]
        reviewed_side = str(leg0.get("side") if isinstance(leg0, dict) else getattr(leg0, "side", "") or "").lower()
        if not cid:
            cid = str(
                (leg0.get("option_id") or leg0.get("instrument_id"))
                if isinstance(leg0, dict)
                else getattr(leg0, "option_id", "") or ""
            ).strip()

    reviewed_dir = str(cand.get("direction") or "").lower()
    if reviewed_side in ("sell", "buy"):
        is_credit = (reviewed_side == "sell")
    elif reviewed_dir in ("credit", "debit"):
        is_credit = (reviewed_dir == "credit")
    elif strat_name in ("wheel_csp", "wheel_cc", "bull_put_credit", "bear_call_credit") or "credit" in strat_name:
        is_credit = True
    else:
        is_credit = False

    side = "sell" if is_credit else "buy"
    direction = "credit" if is_credit else "debit"

    # Build legs preserving multi-leg reviewed structures if present
    order_legs: List[OrderLeg] = []
    raw_leg_entries: List[Any] = []
    if is_multi_leg:
        for lg in reviewed_legs:
            if isinstance(lg, OrderLeg):
                lg_oid = str(lg.option_id or "").strip()
                lg_side = str(lg.side or "").lower()
                lg_eff = str(lg.position_effect or "open").lower()
                lg_ratio = int(lg.ratio_quantity or 1)
                if not lg_oid or lg_side not in ("buy", "sell") or lg_ratio < 1:
                    raise ValueError(f"Malformed OrderLeg in multi-leg candidate: {lg!r}")
                order_legs.append(OrderLeg(option_id=lg_oid, side=lg_side, position_effect=lg_eff, ratio_quantity=lg_ratio))
                raw_leg_entries.append(lg)
            elif isinstance(lg, dict):
                lg_oid = str(lg.get("option_id") or lg.get("instrument_id") or "").strip()
                lg_side = str(lg.get("side") or "").lower()
                lg_eff = str(lg.get("position_effect") or "open").lower()
                lg_ratio = int(lg.get("ratio_quantity") or 1)
                if not lg_oid or lg_side not in ("buy", "sell") or lg_ratio < 1:
                    raise ValueError(f"Malformed leg dict in multi-leg candidate: {lg!r}")
                order_legs.append(OrderLeg(option_id=lg_oid, side=lg_side, position_effect=lg_eff, ratio_quantity=lg_ratio))
                raw_leg_entries.append(lg)
            else:
                raise ValueError(f"Unsupported leg object in multi-leg candidate: {lg!r}")
    else:
        if not cid:
            raise ValueError(f"Missing contract_id for single-leg candidate on {sym}")
        order_legs = [OrderLeg(option_id=cid, side=side, position_effect="open", ratio_quantity=1)]
        raw_leg_entries = [reviewed_legs[0]] if (isinstance(reviewed_legs, list) and len(reviewed_legs) == 1) else [None]

    # Enforce covered-call / uncovered short-call inventory constraint (NEVER allow naked short call)
    if not is_multi_leg:
        if (strat_name == "wheel_cc" or (is_credit and opt_type == "call")) and equity_shares < 100.0 * qty:
            raise ValueError(
                f"Covered call / short call on {sym} requires >= {100.0 * qty:.0f} uncommitted equity shares (found {equity_shares:.2f})"
            )
    else:
        if opt_type == "call" or "call" in strat_name:
            sell_ratio = sum(lg.ratio_quantity for lg in order_legs if lg.side == "sell")
            buy_ratio = sum(lg.ratio_quantity for lg in order_legs if lg.side == "buy")
            net_uncovered_calls = max(0, sell_ratio - buy_ratio) * qty
            if net_uncovered_calls > 0 and equity_shares < 100.0 * net_uncovered_calls:
                raise ValueError(
                    f"Uncovered short call ratio on {sym} requires >= {100.0 * net_uncovered_calls:.0f} shares (found {equity_shares:.2f})"
                )

    # Exact signed delta exposure per option share (positive = bullish/downside risk, negative = bearish/hedge)
    if opt_type == "put":
        signed_opt_delta = +abs(raw_delta) if is_credit else -abs(raw_delta)
    else:
        signed_opt_delta = -abs(raw_delta) if is_credit else +abs(raw_delta)
    net_delta = equity_shares + (signed_opt_delta * OPTION_CONTRACT_MULTIPLIER * qty)

    # Effective strategy label: ONLY a LONG put (buy_to_open, debit) on held equity is a protective hedge!
    # NEVER mislabel a short put (wheel_csp, sell_to_open) as a protective collar!
    effective_strategy = strat_name or (
        "wheel_csp" if (is_credit and opt_type == "put")
        else ("wheel_cc" if (is_credit and opt_type == "call") else f"momentum_{opt_type}")
    )
    if (not is_multi_leg) and opt_type == "put" and (not is_credit) and equity_shares >= 1.0:
        effective_strategy = "protective_put" if strat_name in ("", "protective_put", "momentum_put") else strat_name

    pop_val = _safe_finite_float(cand.get("pop"), None)
    orig_ev = _safe_finite_float(cand.get("expected_value"), None)
    spread_width: Optional[float] = None
    leg_exec_details: List[Dict[str, Any]] = []

    if is_multi_leg:
        # Multi-leg executable pricing STRICTLY from matched contemporaneous leg quotes:
        # Credit spread: natural_credit = sum(sell_leg_bid * ratio) - sum(buy_leg_ask * ratio)
        # Debit spread: natural_debit = sum(buy_leg_ask * ratio) - sum(sell_leg_bid * ratio)
        natural_net_cashflow = 0.0
        total_ratio_legs = 0
        for lg, raw_lg in zip(order_legs, raw_leg_entries):
            q_bid, q_ask, q_mark = _resolve_leg_book_quote(
                lg.option_id,
                leg_quotes=leg_quotes,
                cand=cand,
                leg_raw=raw_lg,
                allow_top_level_fallback=False,
            )
            ratio = int(lg.ratio_quantity)
            total_ratio_legs += ratio
            if lg.side == "sell":
                natural_net_cashflow += q_bid * ratio
                leg_px = q_bid
            else:
                natural_net_cashflow -= q_ask * ratio
                leg_px = q_ask
            leg_exec_details.append({
                "option_id": lg.option_id,
                "side": lg.side,
                "ratio_quantity": ratio,
                "bid": q_bid,
                "ask": q_ask,
                "mark": q_mark,
                "exec_price": leg_px,
            })

        spread_width = _infer_spread_width(cand, reviewed_legs)
        fees = round(fee_rate * total_ratio_legs * qty, 2)

        if is_credit:
            natural_credit = round(natural_net_cashflow, 4)
            natural_debit = 0.0
            if natural_credit <= 0.0:
                raise ValueError(
                    f"Multi-leg credit spread on {sym} has non-positive natural executable credit (${natural_credit:.4f})"
                )
            if spread_width is not None and natural_credit >= spread_width:
                raise ValueError(
                    f"Multi-leg credit spread natural credit (${natural_credit:.4f}) >= spread width (${spread_width:.4f})"
                )
            exec_price = natural_credit
            limit_price = round(natural_credit, 2)
            if limit_price <= 0.0:
                raise ValueError(f"Multi-leg credit spread on {sym} rounds to non-positive limit price (${natural_credit:.4f})")
            gross_credit_usd = round(natural_credit * OPTION_CONTRACT_MULTIPLIER * qty, 2)
            net_credit_usd = round(gross_credit_usd - fees, 2)
            if net_credit_usd <= 0.0:
                raise ValueError(
                    f"Multi-leg credit spread on {sym} has non-positive net credit after fees (${net_credit_usd:.2f})"
                )
            max_profit = net_credit_usd
            if spread_width is not None and spread_width > 0.0:
                max_loss = round(max(0.0, (spread_width - natural_credit) * OPTION_CONTRACT_MULTIPLIER * qty + fees), 2)
                collateral_required = max_loss
            else:
                fallback_ml = _safe_finite_float(cand.get("max_loss"), None)
                if fallback_ml is None or fallback_ml <= 0.0:
                    raise ValueError(f"Multi-leg credit spread on {sym} missing spread_width/strikes for collateral calculation")
                max_loss = round(fallback_ml * qty + fees, 2)
                collateral_required = max_loss
            required_debit = 0.0
            net_premium = round(natural_credit, 4)
        else:
            natural_debit = round(-natural_net_cashflow, 4)
            natural_credit = 0.0
            if natural_debit <= 0.0:
                raise ValueError(
                    f"Multi-leg debit spread on {sym} has non-positive natural executable debit (${natural_debit:.4f})"
                )
            if spread_width is not None and natural_debit >= spread_width:
                raise ValueError(
                    f"Multi-leg debit spread natural debit (${natural_debit:.4f}) >= spread width (${spread_width:.4f})"
                )
            exec_price = natural_debit
            limit_price = round(natural_debit, 2)
            if limit_price <= 0.0:
                raise ValueError(f"Multi-leg debit spread on {sym} rounds to non-positive limit price (${natural_debit:.4f})")
            required_debit = round(natural_debit * OPTION_CONTRACT_MULTIPLIER * qty + fees, 2)
            collateral_required = required_debit
            max_loss = required_debit
            max_profit = (
                round(max(0.0, (spread_width - natural_debit) * OPTION_CONTRACT_MULTIPLIER * qty - fees), 2)
                if (spread_width is not None and spread_width > 0.0)
                else None
            )
            net_premium = round(-natural_debit, 4)

        # Recompute EV strictly from refreshed spread economics
        ev_estimates: List[float] = []
        if pop_val is not None and 0.0 <= pop_val <= 1.0 and max_profit is not None and max_loss is not None:
            ev_estimates.append(round(pop_val * max_profit - (1.0 - pop_val) * max_loss, 2))
        if orig_ev is not None:
            orig_prem = _safe_finite_float(
                cand.get("orig_net_premium") if cand.get("orig_net_premium") is not None else cand.get("net_premium"),
                None,
            )
            if orig_prem is not None and abs(orig_prem) > 0.0:
                orig_qty_base = max(1, int(cand.get("orig_quantity") or qty))
                orig_ev_per_c = orig_ev / orig_qty_base
                if is_credit:
                    ev_estimates.append(round((orig_ev_per_c + (natural_credit - abs(orig_prem)) * OPTION_CONTRACT_MULTIPLIER) * qty - fees, 2))
                else:
                    ev_estimates.append(round((orig_ev_per_c - (natural_debit - abs(orig_prem)) * OPTION_CONTRACT_MULTIPLIER) * qty - fees, 2))
        if ev_estimates:
            recomputed_ev = min(ev_estimates)
        else:
            recomputed_ev = round((orig_ev if orig_ev is not None else 0.0) - fees, 2)
        if is_credit and max_profit is not None:
            recomputed_ev = min(recomputed_ev, max_profit)
    else:
        # Single-leg executable pricing strictly from refreshed finite uncrossed bid/ask
        q_bid, q_ask, q_mark = _resolve_leg_book_quote(
            cid,
            leg_quotes=leg_quotes,
            cand=cand,
            leg_raw=raw_leg_entries[0],
            allow_top_level_fallback=True,
        )
        fees = round(fee_rate * 1 * qty, 2)
        leg_exec_details.append({
            "option_id": cid,
            "side": side,
            "ratio_quantity": 1,
            "bid": q_bid,
            "ask": q_ask,
            "mark": q_mark,
            "exec_price": q_bid if is_credit else q_ask,
        })
        strike_val = _safe_finite_float(cand.get("strike") if cand.get("strike") is not None else cand.get("strike_price"), 0.0) or 0.0

        if is_credit:
            exec_price = round(q_bid, 4)
            limit_price = max(0.01, round(q_bid, 2))
            natural_credit = exec_price
            natural_debit = 0.0
            gross_credit_usd = round(q_bid * OPTION_CONTRACT_MULTIPLIER * qty, 2)
            net_credit_usd = round(gross_credit_usd - fees, 2)
            if net_credit_usd <= 0.0:
                raise ValueError(
                    f"Single-leg credit option on {sym} has non-positive net credit after fees (${net_credit_usd:.2f})"
                )
            required_debit = 0.0
            max_profit = net_credit_usd
            if effective_strategy == "wheel_cc" or opt_type == "call":
                collateral_required = 0.0
                max_loss = None
            else:
                if strike_val > 0.0:
                    collateral_required = round(strike_val * OPTION_CONTRACT_MULTIPLIER * qty, 2)
                    max_loss = round(max(0.0, collateral_required - net_credit_usd), 2)
                else:
                    orig_coll = _safe_finite_float(
                        cand.get("orig_collateral_required") if cand.get("orig_collateral_required") is not None else cand.get("collateral_required"),
                        0.0,
                    ) or 0.0
                    collateral_required = round(orig_coll, 2)
                    max_loss = round(max(0.0, collateral_required - net_credit_usd), 2)
            net_premium = round(q_bid, 4)

            # Recompute EV shifting by exact bid movement & fees
            orig_bid = _safe_finite_float(
                cand.get("orig_bid")
                if cand.get("orig_bid") is not None
                else (
                    cand.get("orig_net_premium")
                    if cand.get("orig_net_premium") is not None
                    else (cand.get("net_premium") if cand.get("net_premium") is not None else cand.get("bid"))
                ),
                None,
            )
            if orig_ev is not None and orig_bid is not None and orig_bid > 0.0:
                orig_qty_base = max(1, int(cand.get("orig_quantity") or qty))
                recomputed_ev = round(((orig_ev / orig_qty_base) + (q_bid - orig_bid) * OPTION_CONTRACT_MULTIPLIER) * qty - fees, 2)
            elif orig_ev is not None:
                recomputed_ev = round(orig_ev - fees, 2)
            else:
                recomputed_ev = round(net_credit_usd, 2)
            recomputed_ev = min(recomputed_ev, max_profit)
        else:
            exec_price = round(q_ask, 4)
            limit_price = max(0.01, round(q_ask, 2))
            natural_credit = 0.0
            natural_debit = exec_price
            required_debit = round(q_ask * OPTION_CONTRACT_MULTIPLIER * qty + fees, 2)
            collateral_required = required_debit
            max_loss = required_debit
            max_profit = None
            net_premium = round(-q_ask, 4)

            # Recompute EV shifting by exact ask debit change & fees
            orig_ask = _safe_finite_float(cand.get("orig_ask"), None)
            if orig_ask is None or orig_ask <= 0.0:
                orig_coll_raw = _safe_finite_float(
                    cand.get("orig_collateral_required")
                    if cand.get("orig_collateral_required") is not None
                    else cand.get("collateral_required"),
                    None,
                )
                orig_qty_base = max(1, int(cand.get("orig_quantity") or qty))
                if orig_coll_raw is not None and orig_coll_raw > 0.0:
                    orig_ask = orig_coll_raw / (OPTION_CONTRACT_MULTIPLIER * orig_qty_base)
                else:
                    orig_prem_raw = _safe_finite_float(
                        cand.get("orig_net_premium") if cand.get("orig_net_premium") is not None else cand.get("net_premium"),
                        None,
                    )
                    if orig_prem_raw is not None and abs(orig_prem_raw) > 0.0:
                        orig_ask = abs(orig_prem_raw)
                    else:
                        orig_ask = _safe_finite_float(cand.get("ask"), None)

            if orig_ev is not None and orig_ask is not None and orig_ask > 0.0:
                orig_qty_base = max(1, int(cand.get("orig_quantity") or qty))
                recomputed_ev = round(((orig_ev / orig_qty_base) - (q_ask - orig_ask) * OPTION_CONTRACT_MULTIPLIER) * qty - fees, 2)
            elif orig_ev is not None:
                recomputed_ev = round(orig_ev - fees, 2)
            else:
                recomputed_ev = round(-required_debit, 2)

    if available_buying_power is not None:
        bp_val = _safe_finite_float(available_buying_power, None)
        if bp_val is None or bp_val < 0.0:
            raise ValueError(f"Invalid available_buying_power: {available_buying_power!r}")
        if (not is_credit) and required_debit > bp_val + 1e-9:
            raise ValueError(
                f"Refreshed required debit (${required_debit:.2f}) exceeds available buying power (${bp_val:.2f}) for {sym}"
            )
        if collateral_required > bp_val + 1e-9:
            raise ValueError(
                f"Refreshed collateral requirement (${collateral_required:.2f}) exceeds available buying power (${bp_val:.2f}) for {sym}"
            )

    payload = OptionOrderPayload(
        account_number=account_number,
        legs=order_legs,
        quantity=qty,
        price=limit_price,
        type="limit",
        direction=direction,
        time_in_force="gfd",
        chain_symbol=sym,
    )
    return {
        "payload": payload,
        "strategy_name": effective_strategy,
        "side": side,
        "direction": direction,
        "is_credit": is_credit,
        "signed_option_delta": round(signed_opt_delta, 4),
        "net_delta": round(net_delta, 2),
        "limit_price": limit_price,
        "exec_price": exec_price,
        "quantity": qty,
        "fees": fees,
        "required_debit": required_debit,
        "collateral_required": collateral_required,
        "natural_credit": natural_credit,
        "natural_debit": natural_debit,
        "net_premium": net_premium,
        "max_profit": max_profit,
        "max_loss": max_loss,
        "expected_value": recomputed_ev,
        "spread_width": spread_width,
        "leg_exec_details": leg_exec_details,
    }


def sync_options_positions_to_db(
    active_records: list,
    snapshot_meta: Optional[Dict[str, Any]] = None,
    expected_account: Optional[str] = None
) -> bool:
    """
    Synchronizes active live options positions to options_positions SQLite table.
    NEVER deletes existing options_positions rows unless snapshot_meta confirms an
    authoritative, complete, account-scoped live_broker snapshot!
    An empty simulated/paper response or partial/errored page sequence MUST preserve
    every previous live position and high-water mark.
    """
    is_prod_db = os.path.normcase(os.path.abspath(DB_PATH)) == _PROD_DB_NORM
    if is_prod_db and (
        "PYTEST_CURRENT_TEST" in os.environ
        or any(
            str(r.get("instrument_id") or "").startswith(("opt-", "pos-", "mock-", "test-"))
            or any(tag in str(r.get("symbol") or "").upper() for tag in ("TEST", "MOCK", "SYNTH", "DUMMY"))
            for r in (active_records or [])
        )
    ):
        return False

    is_auth_live = _is_authoritative_live_snapshot(snapshot_meta, expected_account=expected_account)
    if snapshot_meta is not None and not is_auth_live:
        snap_src = str(snapshot_meta.get("source") or "unknown")
        # Any non-authoritative, incomplete, cross-account, wrong-account, or non-live_broker
        # snapshot MUST preserve all local options_positions rows and high-water marks!
        logger.warning(
            "Skipping destructive/non-authoritative options_positions sync "
            "(source=%s, authoritative=%s, complete=%s, cross_account_mismatch=%s, "
            "account=%s, expected_account=%s, reason=%s, error=%s). Existing rows preserved.",
            snap_src,
            snapshot_meta.get("authoritative"),
            snapshot_meta.get("complete"),
            snapshot_meta.get("cross_account_mismatch"),
            snapshot_meta.get("account_number"),
            expected_account,
            snapshot_meta.get("reason"),
            snapshot_meta.get("error"),
        )
        return False

    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            c = conn.cursor()
            c.execute("""
                CREATE TABLE IF NOT EXISTS options_positions (
                    instrument_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    strategy TEXT,
                    option_type TEXT,
                    strike REAL,
                    expiration_date TEXT,
                    side TEXT,
                    quantity INTEGER,
                    average_open_price REAL,
                    current_mark REAL,
                    unrealized_pnl REAL,
                    unrealized_pnl_pct REAL,
                    collateral_locked REAL,
                    high_watermark REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    created_at TEXT,
                    updated_at TEXT,
                    delta REAL DEFAULT 0.0
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS options_positions_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_number TEXT,
                    source TEXT,
                    authoritative INTEGER,
                    complete INTEGER,
                    observed_at TEXT,
                    generation TEXT,
                    position_count INTEGER,
                    committed_at TEXT
                )
            """)
            # Dynamic DDL column check: in sync_options_positions_to_db(), query PRAGMA table_info(options_positions)
            # and run ALTER TABLE options_positions ADD COLUMN delta REAL DEFAULT 0.0 if delta is missing in pre-existing tables.
            cols = [info[1] for info in c.execute("PRAGMA table_info(options_positions)").fetchall()]
            if "delta" not in cols:
                logger.info("Migrating legacy options_positions schema: adding 'delta' column.")
                c.execute("ALTER TABLE options_positions ADD COLUMN delta REAL DEFAULT 0.0")

            can_delete_stale = (
                is_auth_live
                and isinstance(snapshot_meta, dict)
                and snapshot_meta.get("authoritative") is True
                and snapshot_meta.get("complete") is True
                and snapshot_meta.get("source") == "live_broker"
                and not snapshot_meta.get("cross_account_mismatch")
                and (
                    expected_account is None
                    or _extract_account_id(snapshot_meta.get("account_number"))
                    == (_extract_account_id(expected_account) or str(expected_account).strip())
                )
            )
            if can_delete_stale:
                # Authoritative, complete, account-scoped live snapshot: safe to reconcile deletions
                if not active_records:
                    c.execute("DELETE FROM options_positions")
                else:
                    active_ids = [r["instrument_id"] for r in active_records if r.get("instrument_id")]
                    if active_ids:
                        placeholders = ",".join("?" for _ in active_ids)
                        c.execute(f"DELETE FROM options_positions WHERE instrument_id NOT IN ({placeholders})", active_ids)
            else:
                # Non-authoritative or incomplete snapshot: NEVER delete existing rows!
                if not active_records:
                    logger.warning(
                        "Empty options_positions sync skipped without authoritative live snapshot; "
                        "preserving all existing positions and high-water marks."
                    )
                    conn.commit()
                    return False

            for r in active_records:
                c.execute("""
                    INSERT OR REPLACE INTO options_positions (
                        instrument_id, symbol, strategy, option_type, strike,
                        expiration_date, side, quantity, average_open_price,
                        current_mark, unrealized_pnl, unrealized_pnl_pct,
                        collateral_locked, high_watermark, stop_loss, take_profit,
                        created_at, updated_at, delta
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    r.get("instrument_id"),
                    r.get("symbol"),
                    r.get("strategy", "level2_option"),
                    r.get("option_type", "put"),
                    r.get("strike", 0.0),
                    r.get("expiration_date"),
                    "buy" if r.get("side") in ("long", "buy") else "sell",
                    int(r.get("quantity", 1)),
                    r.get("average_open_price", 0.0),
                    r.get("current_mark", 0.0),
                    round(r.get("unrealized_pnl", 0.0), 2),
                    round(r.get("unrealized_pnl_pct", 0.0), 2),
                    round(r.get("collateral_locked", 0.0), 2),
                    round(r.get("high_watermark", 0.0), 4),
                    round(r.get("stop_loss", 0.0), 2),
                    round(r.get("take_profit", 0.0), 2),
                    r.get("created_at"),
                    datetime.now(timezone.utc).isoformat(),
                    float(r.get("delta", 0.0))
                ))

            if isinstance(snapshot_meta, dict):
                c.execute(
                    """
                    INSERT INTO options_positions_snapshots (
                        account_number, source, authoritative, complete,
                        observed_at, generation, position_count, committed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(snapshot_meta.get("account_number") or ""),
                        str(snapshot_meta.get("source") or "unknown"),
                        1 if snapshot_meta.get("authoritative") is True else 0,
                        1 if snapshot_meta.get("complete") is True else 0,
                        str(snapshot_meta.get("observed_at") or ""),
                        str(snapshot_meta.get("generation") if snapshot_meta.get("generation") is not None else ""),
                        len(active_records),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            conn.commit()
            return True
    except Exception as e:
        logger.warning(f"Failed to sync options_positions to DB: {e}")
        return False

def run_options_cycle(
    adopted_order_ids: Optional[Set[str]] = None,
    disable_low_premium_stop_widening: bool = False,
    disable_open_bell_hwm_cooldown: bool = False,
):
    """Executes a single autonomous Level 2 options trading cycle."""
    print("=" * 80)
    print(f"  ENGINE 8: AUTONOMOUS LEVEL 2 OPTIONS PIPELINE (Account {ACCOUNT_NUMBER})")
    print(f"  Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 80)

    in_market_hours = is_regular_market_hours()
    logger.info(f"Market Session Status: {'REGULAR_HOURS (Active Options Exchange)' if in_market_hours else 'OFF_HOURS / NON_REGULAR'}")

    # Load calibrated regression parameters for Level 2 options
    opt_reg_params = load_calibrated_regression_parameters(
        db_path=DB_PATH,
        strategy_name=DEFAULT_STRATEGY_OPTIONS
    )
    calib_opt_tp = float(opt_reg_params.get("rapid_tp_pct", 35.0))
    calib_opt_dip = float(opt_reg_params.get("post_spike_dip_exit_pct", 12.0))
    calib_opt_sl = float(opt_reg_params.get("stop_loss_pct", 30.0))
    calib_opt_min_score = float(opt_reg_params.get("min_catalyst_score", 0.70))
    logger.info(
        f"Calibrated Options Parameters: Strategy={opt_reg_params.get('strategy_name')}, "
        f"RapidTP=+{calib_opt_tp:.1f}%, DipExit={calib_opt_dip:.1f}%, StopLoss=-{calib_opt_sl:.1f}%, "
        f"MinScore={calib_opt_min_score:.2f} (Calibrated: {opt_reg_params.get('calibrated_at')}, Default: {opt_reg_params.get('is_default')})"
    )

    # Construct explicitly in strict live mode (NEVER auto/paper + flipping live afterwards!)
    bridge = RobinhoodOptionsBridge(
        mode="live",
        account_number=ACCOUNT_NUMBER,
        live_orders_enabled=True,
    )

    try:
        # 1. Fetch live portfolio balances
        portfolio_info = bridge.get_portfolio(ACCOUNT_NUMBER)
        p_data = portfolio_info.get("structuredContent", {}).get("data", portfolio_info) if isinstance(portfolio_info, dict) else {}
        if not p_data or not isinstance(p_data, dict):
            p_data = {}

        def _safe_val(v: Any, fallback: float = 0.0) -> float:
            if v is None:
                return fallback
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, dict):
                return _safe_val(v.get("buying_power") or v.get("amount") or v.get("cash") or v.get("equity"), fallback)
            try:
                return float(str(v).replace("$", "").replace(",", "").strip())
            except (ValueError, TypeError):
                return fallback

        total_equity = _safe_val(p_data.get("total_value") or p_data.get("equity") or p_data.get("extended_hours_portfolio_equity"), 0.0)
        equity_val = _safe_val(p_data.get("equity_value"), 0.0)
        cash_available = _safe_val(p_data.get("cash") or p_data.get("cash_available_for_withdrawal") or p_data.get("uninvested_cash"), 0.0)
        buying_power = _safe_val(p_data.get("buying_power"), cash_available)
        options_val = _safe_val(p_data.get("options_value"), max(0.0, round(total_equity - equity_val - cash_available, 4)) if equity_val > 0 else 0.0)
        unsettled_funds = _safe_val(p_data.get("unsettled_funds"), 0.0)

        if cash_available <= 0.0 or total_equity <= 0.0:
            # Fallback to equity bridge if not populated (never invent hardcoded balances)
            try:
                from engine.quant_analyzer import RobinhoodBridge as EquityBridge
                eq_bridge = EquityBridge()
                p_res = eq_bridge.call_tool("get_portfolio", {"account_number": ACCOUNT_NUMBER})
                eq_bridge.close()
                fb_data = p_res.get("structuredContent", {}).get("data", {}) if p_res else {}
                total_equity = _safe_val(fb_data.get("total_value") or fb_data.get("equity"), total_equity)
                equity_val = _safe_val(fb_data.get("equity_value"), equity_val)
                cash_available = _safe_val(fb_data.get("cash"), cash_available)
                buying_power = _safe_val(fb_data.get("buying_power"), cash_available)
                options_val = _safe_val(fb_data.get("options_value"), max(0.0, round(total_equity - equity_val - cash_available, 4)) if equity_val > 0 else options_val)
                unsettled_funds = _safe_val(fb_data.get("unsettled_funds"), unsettled_funds)
            except Exception as e_fb:
                logger.warning(f"Portfolio fallback error: {e_fb}")

        unsettled_reinvested = round(max(0.0, unsettled_funds - cash_available), 2)
        unsettled_unspent = round(min(max(0.0, cash_available), unsettled_funds), 2)
        unsettled_pending_bp_credit = round(max(0.0, min(unsettled_funds, cash_available - buying_power)), 2)
        continuation_padding = round(max(1000.0, total_equity * (1.0 / 3.0)), 2)
        real_liquidatable_assets = round(max(0.0, (equity_val if equity_val > 0 else max(0.0, total_equity - options_val - cash_available)) + cash_available), 2)
        hard_liquidation_cap = round(max(0.0, min(total_equity - continuation_padding, real_liquidatable_assets - continuation_padding)), 2)

        print(
            f"[*] Account Total Value: ${total_equity:.2f} | Equities: ${equity_val:.2f} | Options: ${options_val:.2f} | "
            f"Spendable Cash/BP: ${cash_available:.2f}/${buying_power:.2f} | "
            f"T+1 Unsettled: ${unsettled_funds:.2f} (${unsettled_reinvested:.2f} Reinvested | ${unsettled_unspent:.2f} Unspent | ${unsettled_pending_bp_credit:.2f} Pending BP) | "
            f"1/3 Continuation Padding: ${continuation_padding:.2f} | Real Assets: ${real_liquidatable_assets:.2f} | Hard Option Cap: ${hard_liquidation_cap:.2f}"
        )

        # 2. Retrieve open options positions with explicit snapshot metadata
        snapshot_meta: Optional[Dict[str, Any]] = None
        open_positions: List[Dict[str, Any]] = []
        if hasattr(bridge, "get_positions_snapshot") and callable(bridge.get_positions_snapshot):
            try:
                raw_snap = bridge.get_positions_snapshot(ACCOUNT_NUMBER, nonzero=True)
                if isinstance(raw_snap, dict) and "positions" in raw_snap and "authoritative" in raw_snap:
                    snapshot_meta = raw_snap
                    open_positions = list(raw_snap.get("positions") or [])
            except Exception as e_snap:
                logger.error(f"Authoritative positions snapshot failed: {e_snap}")
                snapshot_meta = {
                    "positions": [],
                    "authoritative": False,
                    "complete": False,
                    "source": "error",
                    "account_number": ACCOUNT_NUMBER,
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "generation": 0,
                    "error": str(e_snap),
                }
        if snapshot_meta is None:
            try:
                open_positions = bridge.get_positions(ACCOUNT_NUMBER, nonzero=True)
                last_meta = getattr(bridge, "last_positions_snapshot_meta", None)
                if isinstance(last_meta, dict) and "authoritative" in last_meta:
                    snapshot_meta = last_meta
                else:
                    is_bridge_live = getattr(bridge, "is_live", False) is True
                    snapshot_meta = {
                        "authoritative": is_bridge_live,
                        "complete": is_bridge_live,
                        "source": "live_broker" if is_bridge_live else "paper",
                        "account_number": ACCOUNT_NUMBER,
                        "observed_at": datetime.now(timezone.utc).isoformat(),
                        "generation": 1,
                    }
            except Exception as e_pos:
                logger.error(f"Fetching open positions failed: {e_pos}")
                open_positions = []
                snapshot_meta = {
                    "authoritative": False,
                    "complete": False,
                    "source": "error",
                    "account_number": ACCOUNT_NUMBER,
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "generation": 0,
                    "error": str(e_pos),
                }

        if snapshot_meta and (
            snapshot_meta.get("cross_account_mismatch") is True
            or snapshot_meta.get("reason") in ("malformed_position_row", "foreign_account_row", "missing_or_invalid_positions_list")
        ):
            open_positions = []

        print(
            f"[*] Open Option Positions: {len(open_positions)} "
            f"(source={snapshot_meta.get('source')}, authoritative={snapshot_meta.get('authoritative')}, "
            f"complete={snapshot_meta.get('complete')}, cross_account_mismatch={snapshot_meta.get('cross_account_mismatch')})"
        )

        all_orders = bridge.get_orders(ACCOUNT_NUMBER)
        now_dt = datetime.now(timezone.utc)
        order_reconcile = reconcile_resting_orders(
            all_orders=all_orders,
            bridge=bridge,
            account_number=ACCOUNT_NUMBER,
            db_path=DB_PATH,
            adopted_order_ids=adopted_order_ids,
            ttl_minutes=20.0,
            now_utc=now_dt,
        )
        resting_orders = order_reconcile["open_orders"]
        open_order_symbols = order_reconcile["open_order_symbols"]
        blocked_order_symbols = order_reconcile["blocked_symbols"]
        print(
            f"[*] Resting Option Orders: {len(resting_orders)} "
            f"(blocked_symbols={sorted(blocked_order_symbols)}, "
            f"pending_cancel={len(order_reconcile['pending_cancel_order_ids'])}, "
            f"skipped_external={len(order_reconcile['skipped_external_order_ids'])})"
        )

        # 3. Position Management & Lifecycle Defense
        active_records = []
        for pos in open_positions:
            pos_id = str(pos.get("option_id") or pos.get("instrument_id") or pos.get("id") or "").strip()
            sym = pos.get("chain_symbol") or pos.get("symbol")
            qty = float(pos.get("quantity") or 0.0)
            raw_avg_open = pos.get("average_open_price") or pos.get("intraday_average_open_price")
            raw_avg_total = pos.get("average_price")
            if raw_avg_open is not None and float(raw_avg_open or 0.0) > 0.0:
                avg_open = float(raw_avg_open)
            else:
                raw_avg = float(raw_avg_total or 0.0)
                avg_open = (raw_avg / 100.0) if raw_avg >= 25.0 else raw_avg
            side = str(pos.get("type") or pos.get("side") or "long").lower()  # 'long' or 'short'
            is_short = side in ("short", "sell")
            exp_date = pos.get("expiration_date", "")

            # Look up contract & trade metadata by instrument_id and (symbol, expiration_date)
            trade_meta = {}
            prev_hwm = avg_open
            prev_mark = avg_open
            prev_delta = 0.0
            prev_stop = round(avg_open * (1.30 if is_short else 0.70), 2)
            prev_tp = round(avg_open * (0.62 if is_short else 1.38), 2)
            prev_created = None

            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_m:
                    conn_m.execute("PRAGMA busy_timeout=30000;")
                    m_tables = {r[0] for r in conn_m.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    row_p = conn_m.execute(
                        "SELECT strike, option_type, strategy, created_at, high_watermark, current_mark, delta, stop_loss, take_profit FROM options_positions WHERE instrument_id = ?",
                        (pos_id,)
                    ).fetchone() if "options_positions" in m_tables else None
                    if row_p:
                        if float(row_p[0] or 0.0) > 0:
                            trade_meta["strike"] = float(row_p[0])
                        if row_p[1]:
                            trade_meta["option_type"] = row_p[1]
                        if row_p[2]:
                            trade_meta["strategy"] = row_p[2]
                        if row_p[3]:
                            trade_meta["created_at"] = row_p[3]
                            prev_created = row_p[3]
                        if row_p[4] is not None:
                            prev_hwm = max(prev_hwm, float(row_p[4]) if row_p[4] != "" else avg_open)
                        if row_p[5] is not None:
                            prev_mark = float(row_p[5]) if row_p[5] != "" else avg_open
                        if row_p[6] is not None:
                            prev_delta = float(row_p[6]) if row_p[6] != "" else 0.0
                        if row_p[7] is not None:
                            prev_stop = float(row_p[7]) if row_p[7] != "" else prev_stop
                        if row_p[8] is not None:
                            prev_tp = float(row_p[8]) if row_p[8] != "" else prev_tp

                    row_m = conn_m.execute(
                        "SELECT strike, option_type, strategy, created_at FROM options_trades WHERE symbol = ? AND expiration_date = ? AND strike > 0 AND (position_effect = 'open' OR position_effect IS NULL) AND closed_at IS NULL ORDER BY ROWID DESC LIMIT 1",
                        (sym, exp_date)
                    ).fetchone() if "options_trades" in m_tables else None
                    if not row_m and "options_trades" in m_tables:
                        row_m = conn_m.execute(
                            "SELECT strike, option_type, strategy, created_at FROM options_trades WHERE symbol = ? AND expiration_date = ? AND strike > 0 ORDER BY ROWID DESC LIMIT 1",
                            (sym, exp_date)
                        ).fetchone()
                    if row_m and float(row_m[0] or 0.0) > 0:
                        existing_strike = float(trade_meta.get("strike") or 0.0)
                        trade_meta = {
                            "strike": existing_strike if existing_strike > 0 else float(row_m[0]),
                            "option_type": trade_meta.get("option_type") or row_m[1] or "put",
                            "strategy": trade_meta.get("strategy") or row_m[2] or "level2_option",
                            "created_at": trade_meta.get("created_at") or row_m[3]
                        }
            except Exception as e_meta:
                logger.warning(f"Error querying position metadata for {pos_id}: {e_meta}")

            # Fetch live quote for position with transient failure defense
            q_batch = []
            try:
                q_batch = bridge.get_quotes([pos_id]) if pos_id else []
            except Exception as e_q:
                logger.warning(f"Error fetching live quote for {sym} ({pos_id}): {e_q}")
                q_batch = []

            # Compute Eastern Time using zoneinfo for DST safety
            try:
                import zoneinfo
                ny_tz = zoneinfo.ZoneInfo("America/New_York")
                now_et = datetime.now(ny_tz)
            except Exception:
                now_et = datetime.now(timezone(timedelta(hours=-4)))

            dte_days = 30
            try:
                if exp_date:
                    dte_days = max(0, (datetime.fromisoformat(str(exp_date).strip()[:10]).date() - now_et.date()).days)
            except Exception:
                pass

            has_live_quote = False
            q = None
            q_iv_val = 0.0
            exit_eval = None
            q_ok, q_reason, q_info = select_and_validate_exit_quote(
                pos_id=pos_id,
                q_batch=q_batch,
                max_quote_age_seconds=120.0,
                now_utc=now_dt,
            )
            if q_ok and q_info is not None:
                q = q_info["quote"]
                mark = q_info["mark"]
                bid = q_info["bid"]
                ask = q_info["ask"]
                delta_val = q_info["delta"]
                q_iv_val = q_info["iv"]
                exit_eval = evaluate_option_position_exit(
                    side=side,
                    avg_open=avg_open,
                    bid=bid,
                    ask=ask,
                    mark=mark,
                    prev_hwm=prev_hwm,
                    dte_days=dte_days,
                    exp_date=exp_date,
                    now_et=now_et,
                    calib_opt_tp=calib_opt_tp,
                    calib_opt_dip=calib_opt_dip,
                    calib_opt_sl=calib_opt_sl,
                    disable_low_premium_stop_widening=disable_low_premium_stop_widening,
                    disable_open_bell_hwm_cooldown=disable_open_bell_hwm_cooldown,
                )
                if exit_eval.get("quote_valid", True):
                    pnl = (avg_open - mark) * qty * 100.0 if is_short else (mark - avg_open) * qty * 100.0
                    pnl_pct = exit_eval["mark_pnl_pct"]
                    hwm = exit_eval["hwm"]
                    eff_stop = exit_eval["eff_stop"]
                    eff_tp = exit_eval["eff_tp"]
                    has_live_quote = True
                    print(f"    -> [{sym}] {side.upper()} {qty}x Contract @ ${avg_open:.2f} | Bid: ${bid:.2f} | Mark: ${mark:.2f} | Ask: ${ask:.2f} | PnL: ${pnl:+.2f} ({pnl_pct:+.2f}%)")
                else:
                    exit_eval = None
            else:
                logger.warning(f"    -> [{sym}] Rejecting exit quote for open position ({pos_id}): {q_reason}")

            if not has_live_quote:
                logger.warning(
                    f"    -> [{sym}] Live quote unavailable for open position ({pos_id}). "
                    f"Retaining existing DB state: Mark=${prev_mark:.2f}, HWM=${prev_hwm:.2f}, Stop=${prev_stop:.2f}"
                )
                mark = prev_mark
                bid = 0.0
                ask = 0.0
                delta_val = prev_delta
                hwm = prev_hwm
                eff_stop = prev_stop
                eff_tp = prev_tp
                pnl = (avg_open - mark) * qty * 100.0 if is_short else (mark - avg_open) * qty * 100.0
                pnl_pct = (((avg_open - mark) if is_short else (mark - avg_open)) / avg_open * 100.0) if avg_open > 0 else 0.0

            strike_val = float(trade_meta.get("strike") or pos.get("strike_price") or 0.0)
            pos_opt = pos.get("option_type")
            if not pos_opt and isinstance(pos.get("instrument"), dict):
                pos_opt = pos["instrument"].get("type") or pos["instrument"].get("option_type")
            if not pos_opt and str(pos.get("type", "")).lower() in ("call", "put"):
                pos_opt = str(pos.get("type")).lower()
            opt_type_val = trade_meta.get("option_type") or pos_opt or "put"
            strat_val = trade_meta.get("strategy", "level2_option")
            c_at = trade_meta.get("created_at") or prev_created or pos.get("opened_at", datetime.now(timezone.utc).isoformat())

            # Unconditionally preserve position because broker confirmed it is open
            active_records.append({
                "instrument_id": pos_id,
                "symbol": sym,
                "strategy": strat_val,
                "option_type": opt_type_val,
                "strike": strike_val,
                "expiration_date": exp_date,
                "side": side,
                "quantity": int(qty),
                "average_open_price": avg_open,
                "current_mark": mark,
                "unrealized_pnl": pnl,
                "unrealized_pnl_pct": pnl_pct,
                "collateral_locked": avg_open * qty * 100.0,
                "high_watermark": hwm,
                "stop_loss": eff_stop,
                "take_profit": eff_tp,
                "created_at": c_at,
                "delta": delta_val
            })

            # Do not evaluate exit triggers off-hours or without a confirmed live quote
            if not in_market_hours or not has_live_quote or exit_eval is None:
                continue

            exit_reason = exit_eval["exit_reason"]
            exit_price = exit_eval["exit_price"]
            close_dir = exit_eval["close_dir"]
            close_side = exit_eval["close_side"]

            if exit_reason and math.isfinite(exit_price) and exit_price > 0.0:
                has_resting_close = any(
                    any(
                        str(leg.get("option_id") or leg.get("instrument_id") or "").strip() == pos_id
                        and str(leg.get("position_effect") or "").strip().lower() == "close"
                        for leg in (ro.get("legs") or [])
                        if isinstance(leg, dict)
                    )
                    for ro in resting_orders
                )
                if has_resting_close:
                    logger.info(f"Skipping duplicate close order for {sym} ({pos_id}); resting/pending-cancel close order already active.")
                    continue
                logger.info(f"Option Exit Triggered for {sym} ({pos_id}): {exit_reason} @ limit ${exit_price:.2f}")
                close_ref = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ACCOUNT_NUMBER}:{pos_id}:close:{now_et.strftime('%Y-%m-%d')}:{exit_price:.2f}"))
                close_payload = {
                    "account_number": ACCOUNT_NUMBER,
                    "type": "limit",
                    "time_in_force": "gfd",
                    "quantity": int(qty),
                    "price": f"{exit_price:.2f}",
                    "direction": close_dir,
                    "chain_symbol": sym,
                    "underlying_type": "equity",
                    "ref_id": close_ref,
                    "legs": [{
                        "option_id": pos_id,
                        "side": close_side,
                        "position_effect": "close",
                        "ratio_quantity": 1
                    }]
                }
                rev = bridge.review_order(close_payload)
                checks = rev.get("order_checks") if isinstance(rev, dict) else None
                if isinstance(checks, dict) and checks:
                    check_str = json.dumps(checks).lower()
                    if "tick" in check_str or "0.05" in check_str or "increment" in check_str:
                        snapped_px = (
                            max(0.05, round(math.ceil((exit_price - 1e-9) * 20.0) / 20.0, 2))
                            if is_short
                            else max(0.05, round(math.floor((exit_price + 1e-9) * 20.0) / 20.0, 2))
                        )
                        if abs(snapped_px - exit_price) > 1e-6:
                            exit_price = snapped_px
                            close_payload["price"] = f"{exit_price:.2f}"
                            rev = bridge.review_order(close_payload)
                            checks = rev.get("order_checks") if isinstance(rev, dict) else None
                if isinstance(checks, dict) and not checks:
                    fill = bridge.place_order(close_payload)
                    broker_close_id = fill.get("id") or fill.get("order_id") if isinstance(fill, dict) else None
                    logger.info(f"Option close order placed for {sym}: {broker_close_id}")
                    order_state = str((fill.get("state") if isinstance(fill, dict) else None) or "unknown").lower()
                    mult = 100.0
                    record_closing_fill(
                        fill=fill if isinstance(fill, dict) else {},
                        close_ref=close_ref,
                        sym=sym,
                        opt_type_val=opt_type_val,
                        strike_val=strike_val,
                        exp_date=exp_date,
                        close_side=close_side,
                        close_dir=close_dir,
                        qty=qty,
                        exit_price=exit_price,
                        avg_open=avg_open,
                        side="short" if is_short else "long",
                        delta=delta_val,
                        iv=q_iv_val,
                        mult=mult,
                        instrument_id=pos_id,
                    )
                    if order_state in ("filled", "partially_filled"):
                        try:
                            raw_filled = (
                                fill.get("processed_quantity")
                                or fill.get("filled_quantity")
                                or fill.get("cumulative_quantity")
                            ) if isinstance(fill, dict) else None
                            filled_close_qty = int(float(raw_filled)) if raw_filled is not None else (int(qty) if order_state == "filled" else 0)
                            apply_option_close_fill_to_db(
                                db_path=DB_PATH,
                                instrument_id=pos_id,
                                symbol=sym,
                                option_type=opt_type_val,
                                strike=strike_val,
                                expiration_date=exp_date,
                                closed_qty=filled_close_qty,
                                order_state=order_state,
                            )
                        except Exception as e_cl:
                            logger.debug("Close timestamp update skipped for %s: %s", sym, e_cl)
                else:
                    logger.warning(f"Option close order review blocked for {sym}: {rev}")

        is_mock_bridge = getattr(bridge, "__class__", None) and str(
            getattr(bridge.__class__, "__module__", "")
        ).startswith("unittest.mock")
        is_prod_db_cycle = os.path.normcase(os.path.abspath(DB_PATH)).endswith(
            os.path.normcase(os.path.join("database", "trading_memory.db"))
        )
        if not (is_prod_db_cycle and is_mock_bridge):
            sync_options_positions_to_db(
                active_records,
                snapshot_meta=snapshot_meta,
                expected_account=ACCOUNT_NUMBER,
            )

        # Do not place new orders if broker holdings snapshot was not authoritative/complete
        if not _is_authoritative_live_snapshot(snapshot_meta, expected_account=ACCOUNT_NUMBER):
            logger.warning(
                "Skipping new options screening/placement because holdings snapshot is not authoritative/complete live_broker."
            )
            return

        # 4. Opportunity Screening (Only during regular market hours with spendable cash-backed funds >= $15)
        if not in_market_hours:
            print("[*] Options exchanges closed (outside 9:30 AM - 4:00 PM EDT). Standing by for next market session.")
            return

        spendable_limited_margin = buying_power + unsettled_pending_bp_credit if buying_power > 0 else cash_available
        if spendable_limited_margin < 15.0:
            print(f"[*] Available buying power (${spendable_limited_margin:.2f}) below minimum $15.00 options threshold. Capital strictly protected.")
            return

        total_active = len(open_positions) + len(resting_orders)
        if total_active >= 4:
            print(f"[*] Maximum concurrent option positions/orders reached ({total_active}/4). Monitoring existing positions.")
            return

        # 5. Screen liquid high-conviction underlyings
        print("\n[*] Screening Level 2 Option Opportunities with GPU Monte Carlo & OSINT Radar...")
        pricer = GPUOptionsPricer(device="cuda" if bridge.is_live else "cpu")
        risk_guard = OptionsRiskGuard(
            max_capital=max(1000.0, hard_liquidation_cap),
            cash_balance=max(spendable_limited_margin, 100.0),
            max_debit_clamp=max(250.0, hard_liquidation_cap * 0.45)
        )
        strategy_matrix = StrategyMatrix(pricer=pricer, account_number=ACCOUNT_NUMBER)
        osint_radar = OSINTRadar(offline_mode=not bridge.is_live)

        scanner = LiveRadarScanner(
            bridge=bridge,
            pricer=pricer,
            risk_guard=risk_guard,
            strategy_matrix=strategy_matrix,
            osint_radar=osint_radar
        )

        # Target liquid underlyings matching account scale and momentum compounders
        target_tickers = ["SOFI", "HOOD", "PLTR", "F", "IONQ", "OKLO", "APLD", "NVDA", "NFLX", "NU", "RRC", "SMR", "DIS", "NCLH", "SPY", "QQQ"]
        max_strike_allowed = 250.0

        candidates = scanner.scan_live_radar(
            tickers=target_tickers,
            min_pop=0.70,
            max_strike=max_strike_allowed,
            top_n=3,
            strategy="level2"
        )

        print(f"[*] Evaluated {len(candidates)} high-conviction Level 2 candidates.")

        # Genuinely filter candidates against calibrated catalyst hurdle
        candidates = filter_candidate_options(
            candidates,
            min_catalyst_score=calib_opt_min_score,
            discovery_db_path=Path(DB_PATH).parent / "discovery.db"
        )
        print(f"[*] {len(candidates)} candidates passed calibrated catalyst hurdle (>= {calib_opt_min_score:.2f}).")

        # 6. Assess top candidate for execution
        # Query 24-hour closed options, core equity, and experimental tactical exits to prevent churn
        churn_symbols = get_24h_churn_symbols(DB_PATH, cutoff_hours=24)

        # Pre-fetch live equity inventory for covered-call / collar collateral verification
        live_equity_shares_map: Dict[str, float] = {}
        if hasattr(bridge, "get_equity_positions") and callable(bridge.get_equity_positions):
            try:
                eq_pos_list = bridge.get_equity_positions(ACCOUNT_NUMBER, nonzero=True)
                if isinstance(eq_pos_list, list):
                    for ep in eq_pos_list:
                        if not isinstance(ep, dict):
                            continue
                        esym = str(ep.get("symbol") or "").upper()
                        sh = float(ep.get("shares") if ep.get("shares") is not None else (ep.get("quantity") or 0.0))
                        locked = float(ep.get("shares_locked") or ep.get("shares_held_for_options_collateral") or 0.0)
                        if esym:
                            live_equity_shares_map[esym] = max(0.0, sh - locked)
            except Exception as e_eq_pos:
                logger.warning(f"Live equity positions lookup failed: {e_eq_pos}")

        executed_trade = False
        for cand in candidates:
            strat_name = cand.get("strategy_name", "")
            sym = str(cand.get("symbol") or cand.get("ticker") or "").strip().upper()
            strike = _safe_finite_float(cand.get("strike"), 0.0) or 0.0
            pop = _safe_finite_float(cand.get("pop"), 0.0) or 0.0
            exp_date = cand.get("expiration_date", "")
            opt_type = str(cand.get("option_type") or cand.get("type") or "").lower()
            pre_ev = _safe_finite_float(cand.get("expected_value"), 0.0) or 0.0
            pre_cost_req = _safe_finite_float(cand.get("collateral_required"), 0.0) or 0.0
            cid = cand.get("contract_id")

            print(f"    Candidate: {sym} {strat_name} {opt_type.upper()} ${strike:.2f} Exp {exp_date} | POP: {pop:.1%} | Pre-Refresh EV: ${pre_ev:.2f} | Pre-Refresh Cost: ${pre_cost_req:.2f}")

            # Prevent duplicate exposure on existing positions, resting orders, external orders, or pending-cancel orders
            active_symbols = {
                str(p.get("chain_symbol") or p.get("symbol") or "").strip().upper()
                for p in open_positions
                if str(p.get("chain_symbol") or p.get("symbol") or "").strip()
            } | {
                str(ro.get("chain_symbol") or ro.get("symbol") or "").strip().upper()
                for ro in resting_orders
                if str(ro.get("chain_symbol") or ro.get("symbol") or "").strip()
            } | blocked_order_symbols
            if sym in active_symbols:
                logger.info(f"Position or open/pending-cancel order already active on {sym}. Skipping to prevent duplicate exposure.")
                continue

            if sym in churn_symbols:
                logger.info(f"Candidate {sym} skipped: 24-Hour Anti-Churn Rule active (exited within 24h).")
                continue

            # Genuinely enforce calibrated catalyst score hurdle before order creation
            cand_cat_score = cand.get("catalyst_score")
            if cand_cat_score is None:
                cand_cat_score = get_symbol_catalyst_score(sym, Path(DB_PATH).parent / "discovery.db")
                if cand_cat_score == 0.0:
                    cand_cat_score = float(cand.get("sentiment", cand.get("osint_bias", 0.0)) or 0.0)
                cand["catalyst_score"] = cand_cat_score

            opt_type_cand = str(cand.get("option_type") or cand.get("type") or "").lower()
            is_aligned_put = (opt_type_cand == "put" and float(cand_cat_score) <= -float(calib_opt_min_score))
            if float(cand_cat_score) < float(calib_opt_min_score) and not is_aligned_put:
                logger.info(
                    f"Candidate {sym} passed: Catalyst score ({cand_cat_score:.2f}) "
                    f"below calibrated hurdle ({calib_opt_min_score:.2f})."
                )
                continue

            # Resolve uncommitted equity shares from live broker first, then DB
            equity_shares = float(live_equity_shares_map.get(sym.upper(), 0.0))
            if equity_shares <= 0.0:
                try:
                    with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_eq:
                        conn_eq.execute("PRAGMA busy_timeout=30000;")
                        eq_row = conn_eq.execute("SELECT shares, avg_cost, current_price FROM live_positions WHERE symbol = ? AND shares > 0.001", (sym,)).fetchone()
                        if eq_row:
                            equity_shares = float(eq_row[0])
                except Exception as e_eq:
                    logger.debug("Cross-asset equity lookup skipped for %s: %s", sym, e_eq)

            # Final order-boundary live provenance verification (rejects synthetic/stale/missing-leg/non-contemporaneous/disconnected)
            prov_ok, prov_reason, refreshed = validate_live_candidate_for_execution(cand, bridge)
            if not prov_ok or refreshed is None:
                logger.warning(f"Candidate {sym} blocked at live provenance boundary: {prov_reason}")
                continue

            # Compute spendable buying power BEFORE recomputing refreshed order economics
            is_high_conf_opt = pop >= 0.70 and (cand_cat_score >= calib_opt_min_score or is_aligned_put)
            spendable_for_cand = spendable_limited_margin if is_high_conf_opt else cash_available

            # Preserve pre-refresh reference economics before attaching verified live leg quotes
            cand_live = dict(cand)
            cand_live["orig_bid"] = cand.get("bid")
            cand_live["orig_ask"] = cand.get("ask")
            cand_live["orig_net_premium"] = cand.get("net_premium")
            cand_live["orig_collateral_required"] = cand.get("collateral_required")
            cand_live["orig_quantity"] = cand.get("quantity") or 1
            cand_live["bid"] = refreshed["bid"]
            cand_live["ask"] = refreshed["ask"]
            cand_live["mark"] = refreshed["mark"]
            cand_live["spot"] = refreshed["spot"]
            cand_live["leg_quotes"] = refreshed["leg_quotes"]

            # Recompute executable debit/credit, fees, max_loss, collateral, quantity, EV & buying power strictly from refreshed quotes
            try:
                built = build_option_order_from_candidate(
                    cand_live,
                    equity_shares=equity_shares,
                    account_number=ACCOUNT_NUMBER,
                    leg_quotes=refreshed["leg_quotes"],
                    available_buying_power=spendable_for_cand,
                )
            except ValueError as e_dir:
                logger.warning(f"Candidate {sym} rejected by refreshed economics/direction/buying-power guard: {e_dir}")
                continue

            strat_name = built["strategy_name"]
            is_credit = built["is_credit"]
            side = built["side"]
            direction = built["direction"]
            net_delta = built["net_delta"]
            payload = built["payload"]
            cost_req = float(built["collateral_required"])
            required_debit = float(built["required_debit"])
            ev = float(built["expected_value"])
            net_prem = float(built["net_premium"])
            order_qty = int(built["quantity"])
            if not cid and payload.legs:
                cid = payload.legs[0].option_id

            if opt_type == "put" and (not is_credit) and equity_shares >= 1.0:
                logger.info(f"[CROSS-ASSET HEDGE] {sym}: Owns {equity_shares:.1f} shares. Long Protective Put Debit (Net Delta: {net_delta:+.2f}).")
            elif opt_type == "put" and is_credit:
                logger.info(f"[WHEEL CSP] {sym}: Short Put Credit adds bullish/downside exposure (Net Delta: {net_delta:+.2f}).")
            elif opt_type == "call" and is_credit and equity_shares >= 100.0:
                logger.info(f"[CROSS-ASSET SYNERGY] {sym}: Covered Call Sell-to-Open Yield Harvest (Net Delta: {net_delta:+.2f}).")

            # Enforce hard cash/buying-power boundaries and 1/3 continuation padding using RECOMPUTED refreshed requirements
            effective_cash_req = max(cost_req, required_debit) if (not is_credit) else cost_req
            if (real_liquidatable_assets - effective_cash_req) < continuation_padding or (options_val + effective_cash_req) > hard_liquidation_cap:
                logger.info(
                    f"Candidate {sym} skipped: Refreshed requirement (${effective_cash_req:.2f}) would breach 1/3 continuation padding "
                    f"(${continuation_padding:.2f} on ${real_liquidatable_assets:.2f} real assets)."
                )
                continue
            if effective_cash_req > spendable_for_cand or (strat_name == "wheel_csp" and (strike * OPTION_CONTRACT_MULTIPLIER * order_qty) > spendable_for_cand):
                logger.info(
                    f"Candidate {sym} skipped: Refreshed requirement (${effective_cash_req:.2f}) exceeds spendable funds (${spendable_for_cand:.2f})."
                )
                continue

            # Re-verify EV, POP, and multi-leg minimum natural credit hurdle on RECOMPUTED values
            min_ev_hurdle = max(0.0, _safe_finite_float(cand.get("min_ev"), 0.0) or 0.0)
            if pop < 0.70 or ev <= min_ev_hurdle:
                logger.info(f"Candidate {sym} skipped: Refreshed statistical parameters below hurdle (POP: {pop:.1%}, Refreshed EV: ${ev:.2f} <= ${min_ev_hurdle:.2f})")
                continue
            if len(payload.legs) > 1 and is_credit:
                min_credit_hurdle = max(0.01, _safe_finite_float(cand.get("min_credit"), 0.01) or 0.01)
                if built["natural_credit"] < min_credit_hurdle - 1e-9:
                    logger.info(
                        f"Candidate {sym} skipped: Refreshed multi-leg natural credit (${built['natural_credit']:.2f}) below min hurdle (${min_credit_hurdle:.2f})."
                    )
                    continue

            # Validate institutional spread ceiling on EVERY refreshed leg
            leg_spread_failed = False
            for lg_info in built["leg_exec_details"]:
                l_bid = float(lg_info["bid"])
                l_ask = float(lg_info["ask"])
                l_mid = (l_bid + l_ask) / 2.0
                l_spread = l_ask - l_bid
                if l_mid <= 0.0 or (l_spread / l_mid > 0.08 and not (l_mid < 1.00 and l_spread <= 0.05 + 1e-6)):
                    logger.info(
                        f"Candidate {sym} skipped: Leg {lg_info['option_id']} spread {l_spread:.2f} / mid {l_mid:.2f} exceeds 8% institutional option spread ceiling."
                    )
                    leg_spread_failed = True
                    break
            if leg_spread_failed:
                continue

            # Review order with broker
            logger.info(f"Simulating review_option_order with Robinhood for {sym}...")
            review_res = bridge.review_order(payload)
            order_checks = review_res.get("order_checks") if isinstance(review_res, dict) else None
            if not isinstance(order_checks, dict) or order_checks:
                logger.warning(f"Robinhood review blocked/alerted for {sym}: {order_checks}. Order deferred.")
                continue

            # Execute Live Order!
            logger.info(f">>> EXECUTING LIVE LEVEL 2 OPTIONS TRADE: {sym} {strat_name} {side.upper()} {opt_type.upper()} ${strike:.2f} @ ${payload.price:.2f} x{order_qty}")
            fill_res = bridge.place_order(payload)
            broker_order_id = (fill_res.get("id") or fill_res.get("order_id")) if isinstance(fill_res, dict) else None
            raw_state = fill_res.get("state") if isinstance(fill_res, dict) else None
            state = str(raw_state).lower() if raw_state else "unknown"
            actual_fill_price = extract_broker_fill_price(fill_res, state)
            record_pk = str(broker_order_id) if broker_order_id else f"unacked:{payload.ref_id}"
            logger.info(f"Order broker_id={broker_order_id} (pk={record_pk}) state={state} fill_price={actual_fill_price}")

            # Record in DB (NEVER invent UUID as broker_order_id, NEVER default missing state to 'confirmed', NEVER record limit_price as fill_price)
            trade_record = {
                "order_id": record_pk,
                "broker_order_id": str(broker_order_id) if broker_order_id else None,
                "ref_id": payload.ref_id,
                "instrument_id": cid,
                "symbol": sym,
                "strategy": strat_name,
                "option_type": opt_type,
                "strike": strike,
                "expiration_date": exp_date,
                "side": side,
                "position_effect": "open",
                "quantity": order_qty,
                "remaining_quantity": order_qty if state in ("filled", "partially_filled") else 0,
                "limit_price": payload.price,
                "fill_price": actual_fill_price,
                "direction": payload.direction,
                "premium_total": net_prem,
                "collateral_locked": effective_cash_req,
                "pop": pop,
                "delta": built["signed_option_delta"],
                "iv": cand.get("iv", 0.0),
                "status": state,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "closed_at": None,
                "realized_pnl": 0.0
            }
            record_option_trade(trade_record)
            executed_trade = True
            break

        if not executed_trade:
            print("[*] No candidates cleared strict probabilistic thresholds (POP >= 70%, Positive EV, 100% Cash-Covered) this cycle. Capital strictly preserved.")

    except Exception as e:
        logger.exception(f"Error during options cycle: {e}")
        print(f"[!] Options cycle error: {e}")
    finally:
        bridge.close()

    print("\n" + "=" * 80)
    print("  OPTIONS CYCLE COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    configure_logging()
    run_options_cycle()
