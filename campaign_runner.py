#!/usr/bin/env python3
"""
Master Campaign Orchestrator for 2-Week Autonomous Trading Campaign.
Full-time aggressive execution across all_day_hours and regular_hours.
Integrates:
- 29 global/financial RSS feeds + SQLite memory
- NLP catalyst & sentiment extraction
- Robinhood live trending/mover radar
- NVIDIA GeForce RTX 4080 GPU-accelerated Monte Carlo path simulations (PyTorch CUDA)
- Level 2 order book microstructure & depth analysis
- Active position management (automated dynamic profit-taking & trailing stop-loss exits)
- Robinhood Brokerage MCP Execution on Account YOUR_RH_ACCOUNT_ID
"""

import os
import sys
import json
import math
import sqlite3
import logging
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Any, Optional, Tuple

ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")
sys.path.append(ENGINE_DIR)

from feed_collector import collect_feeds
from nlp_catalyst_extractor import extract_catalysts
from quant_analyzer import RobinhoodBridge, analyze_candidates
from gpu_quant_engine import GPUQuantEngine
from risk_manager import RiskManager
from executor import (
    TradeExecutor,
    get_current_market_session,
    is_market_in_weekend_recess as _executor_is_market_in_weekend_recess,
    evaluate_spread_guard
)
from portfolio_monitor import PortfolioMonitor, extract_current_price
from options_campaign_bridge import Level2OptionsCampaignBridge, KELLY_LEADERS_UNIVERSE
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
        DEFAULT_STRATEGY_EQUITIES
    )
except ImportError:
    try:
        import engine.weekend_historical_regression as _whr
        from engine.weekend_historical_regression import (
            load_calibrated_regression_parameters,
            DEFAULT_STRATEGY_EQUITIES
        )
    except ImportError:
        _whr = None
        load_calibrated_regression_parameters = None
        DEFAULT_STRATEGY_EQUITIES = "ride_the_hype_equities"

if _whr and hasattr(_whr, "ro_connect"):
    def _safe_ro_connect(db_path, timeout=30.0):
        from pathlib import Path
        p = Path(db_path).resolve().as_posix()
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=timeout, factory=_ClosingConnection)
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn
    _whr.ro_connect = _safe_ro_connect



DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database", "trading_memory.db")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "campaign_execution.log")

logger = logging.getLogger("campaign-runner")


def configure_logging() -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

TAKE_PROFIT_PCT_DEFAULT = 5.2   # Rapid profit-taking target (+5.2% core / +6.8% high-beta)
STOP_LOSS_PCT_DEFAULT = 6.0     # Protective trailing stop loss (-6% core / -7% high-beta before profit ratchet)


class TrimResult(tuple):
    """
    A 2-tuple (should_trim: bool, trim_shares: float) supporting tuple unpacking
    and .expected_cash attribute for shortfall liquidity prioritization.
    """
    def __new__(cls, should_trim: bool, trim_shares: float, expected_cash: float = 0.0):
        obj = super().__new__(cls, (bool(should_trim), float(trim_shares)))
        obj._expected_cash = float(expected_cash)
        return obj

    @property
    def should_trim(self) -> bool:
        return self[0]

    @property
    def trim_shares(self) -> float:
        return self[1]

    @property
    def expected_cash(self) -> float:
        return self._expected_cash


def get_tactical_experimental_reserve(db_path: Optional[str] = None, bp: float = 0.0) -> Tuple[float, float]:
    """Computes uninvested experimental reserve ($180 cap) and deployable core cash from experimental_positions."""
    target_db = db_path or DB_PATH
    exp_pos_value = 0.0
    exp_slots_count = 0
    try:
        with closing(sqlite3.connect(target_db, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            exp_rows = cur.execute("SELECT shares, current_price FROM experimental_positions").fetchall()
        exp_slots_count = len(exp_rows)
        exp_pos_value = sum(float(r[0]) * float(r[1]) for r in exp_rows)
    except Exception:
        exp_slots_count = 3
        exp_pos_value = 150.0

    uninvested_exp_reserve = max(0.0, 180.0 - exp_pos_value) if exp_slots_count < 3 else 0.0
    deployable_core_cash = max(0.0, bp - uninvested_exp_reserve)
    return uninvested_exp_reserve, deployable_core_cash


def should_trim_for_liquidity(
    symbol: str,
    needed_cash: float,
    harvest_signal: dict,
    position: Optional[dict] = None,
    session: Optional[str] = None
) -> TrimResult:
    """
    Evaluates whether a position should be trimmed to release cleared liquidity for high-conviction entries.
    
    Shortfall Prioritization Tiers:
    - Tier 1: APPROACHING_TARGET by distance_to_tp ASC
    - Tier 2: TRIM_LOWER_SHARPE
    - Tier 3: TRIM_STAGNANT_CAPITAL
    
    Returns:
        TrimResult: (should_trim, trim_shares) with .expected_cash attribute
    """
    action = harvest_signal.get("action_signal") or harvest_signal.get("action", "")
    if action not in ("APPROACHING_TARGET", "TRIM_LOWER_SHARPE", "TRIM_STAGNANT_CAPITAL", "HARVEST_TAKE_PROFIT"):
        return TrimResult(False, 0.0, 0.0)

    if position is None:
        position = {}
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                c = conn.cursor()
                c.execute("SELECT shares, avg_cost, current_price FROM live_positions WHERE symbol = ?", (symbol,))
                row = c.fetchone()
            if row:
                position = {"shares": float(row[0]), "avg_cost": float(row[1]), "current_price": float(row[2])}
        except Exception:
            pass

    available_shares = float(position.get("shares_available_for_sells") or position.get("shares") or harvest_signal.get("shares", 0.0))
    if available_shares <= 1e-5:
        return TrimResult(False, 0.0, 0.0)

    curr_p = float(position.get("current_price") or harvest_signal.get("current_price") or harvest_signal.get("current", 0.0))
    if curr_p <= 0.01:
        return TrimResult(False, 0.0, 0.0)

    if session is None:
        try:
            session = get_current_market_session()
        except Exception:
            session = "regular_hours"

    # 1. Determine target trim shares
    signal_trim_shares = harvest_signal.get("target_trim_shares")
    if signal_trim_shares is not None and float(signal_trim_shares) > 0:
        target_shares = float(signal_trim_shares)
    elif action == "APPROACHING_TARGET":
        if available_shares >= 2.0:
            target_shares = float(max(1, math.floor(available_shares * 0.40)))
        elif available_shares == 1.0:
            target_shares = 0.5
        else:
            target_shares = round(available_shares * 0.40, 4)
    elif action == "TRIM_LOWER_SHARPE":
        shares_for_needed = math.ceil(needed_cash / curr_p) if (needed_cash > 0 and curr_p > 0) else 1.0
        if available_shares >= 2.0:
            base_trim = float(max(1, math.floor(available_shares * 0.35)))
        elif available_shares == 1.0:
            base_trim = 0.5
        else:
            base_trim = round(available_shares * 0.35, 4)
        target_shares = min(available_shares, max(base_trim, min(float(shares_for_needed), available_shares * 0.50)))
    elif action == "TRIM_STAGNANT_CAPITAL":
        if available_shares >= 2.0:
            target_shares = float(max(1, math.floor(available_shares * 0.33)))
        else:
            target_shares = round(available_shares * 0.33, 4)
    else:  # HARVEST_TAKE_PROFIT
        target_shares = available_shares

    # 2. Apply session constraints (ATS all_day_hours / extended_hours require integer whole shares)
    if session in ("extended_hours", "all_day_hours"):
        target_shares = float(math.floor(target_shares))
        if target_shares < 1.0 and available_shares >= 1.0 and needed_cash >= curr_p * 0.8:
            target_shares = 1.0
        elif target_shares < 1.0:
            return TrimResult(False, 0.0, 0.0)

    target_shares = min(available_shares, target_shares)
    if target_shares <= 0.0:
        return TrimResult(False, 0.0, 0.0)

    expected_cash = round(target_shares * curr_p, 2)
    return TrimResult(True, target_shares, expected_cash)


def prioritize_harvest_candidates_for_shortfall(signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sorts candidate harvest signals for shortfall liquidity prioritization:
    Tier 1: APPROACHING_TARGET ordered by distance_to_tp_pct ASC
    Tier 2: TRIM_LOWER_SHARPE ordered by sharpe_rank ASC
    Tier 3: TRIM_STAGNANT_CAPITAL ordered by efficiency score ASC
    """
    def sort_key(s: Dict[str, Any]) -> Tuple[int, float]:
        act = s.get("action_signal") or s.get("action", "")
        if act == "APPROACHING_TARGET":
            tier = 1
            metric = float(s.get("distance_to_tp_pct") or s.get("dist_to_tp_pct", 0.0))
        elif act == "TRIM_LOWER_SHARPE":
            tier = 2
            metric = float(s.get("sharpe_rank", 0.0))
        elif act == "TRIM_STAGNANT_CAPITAL":
            tier = 3
            metric = float(s.get("eff_score") or s.get("kelly_growth_score", 0.0))
        else:
            tier = 4
            metric = 0.0
        return (tier, metric)

    return sorted(signals, key=sort_key)

def is_market_in_weekend_recess(dt: Optional[datetime] = None) -> bool:
    """Returns True if currently in weekend recess (Friday 8:00 PM EDT to Sunday 8:00 PM EDT)."""
    return _executor_is_market_in_weekend_recess(dt)

def reconcile_sell_order_watermark(
    db_path: str,
    symbol: str,
    held_shares: float,
    sell_order: Optional[Dict[str, Any]],
    fallback_exec_shares: float = 0.0,
) -> Dict[str, Any]:
    """
    Reconciles a sell order response against position_highs watermark persistence.
    NEVER deletes position_highs on merely 'queued', 'confirmed', 'unconfirmed', 'pending',
    'cancelled', 'rejected', or 'unknown' responses — ONLY deletes when confirmed execution
    (state == 'filled' or confirmed partial fills reducing remaining_shares <= 1e-5)
    actually reduces remaining shares to zero.
    """
    order_state = str((sell_order or {}).get("state") or "unknown").lower()
    filled_qty = 0.0
    if isinstance(sell_order, dict):
        raw_filled = (
            sell_order.get("cumulative_quantity")
            or sell_order.get("filled_quantity")
            or sell_order.get("executed_quantity")
        )
        if order_state == "filled":
            try:
                filled_qty = float(raw_filled) if raw_filled is not None else float(fallback_exec_shares or 0.0)
            except (ValueError, TypeError):
                filled_qty = float(fallback_exec_shares or 0.0)
        elif order_state == "partially_filled":
            try:
                filled_qty = float(raw_filled) if raw_filled is not None else 0.0
            except (ValueError, TypeError):
                filled_qty = 0.0

    remaining_shares = max(0.0, float(held_shares) - max(0.0, filled_qty))
    watermark_deleted = False
    if order_state == "filled" and filled_qty > 0.0 and remaining_shares <= 1e-5:
        try:
            with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                conn.execute("DELETE FROM position_highs WHERE symbol = ?", (symbol,))
                conn.commit()
                watermark_deleted = True
        except Exception:
            watermark_deleted = False

    return {
        "state": order_state,
        "filled_qty": filled_qty,
        "remaining_shares": remaining_shares,
        "watermark_deleted": watermark_deleted,
    }


def update_and_get_position_high(db_path: str, symbol: str, current_price: float, avg_cost: float) -> float:
    """Maintains a persistent high-watermark for each position to calculate true trailing stops."""
    try:
        with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS position_highs (
                    symbol TEXT PRIMARY KEY,
                    peak_price REAL,
                    entry_cost REAL,
                    updated_at TEXT
                )
            """)
            row = cur.execute("SELECT peak_price FROM position_highs WHERE symbol = ?", (symbol,)).fetchone()
            now_str = datetime.now(timezone.utc).isoformat()
            anchor = max(current_price, avg_cost)
            if row and row[0] is not None:
                hist_peak = float(row[0])
                peak = max(hist_peak, anchor) if hist_peak <= anchor * 1.50 else anchor
                cur.execute("UPDATE position_highs SET peak_price = ?, entry_cost = ?, updated_at = ? WHERE symbol = ?", (peak, avg_cost, now_str, symbol))
            else:
                peak = anchor
                cur.execute("INSERT INTO position_highs (symbol, peak_price, entry_cost, updated_at) VALUES (?, ?, ?, ?)", (symbol, peak, avg_cost, now_str))
            conn.commit()
        return peak
    except Exception as e:
        logger.warning("Error updating position peak for %s: %s", symbol, e)
        return max(current_price, avg_cost)

def run_campaign_cycle():
    print(f"\n=======================================================")
    print(f"  2-WEEK AUTONOMOUS TRADING CAMPAIGN - AGGRESSIVE CYCLE")
    print(f"  Timestamp: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"=======================================================")
    logger.info("Starting aggressive automated campaign cycle...")

    # Ingest calibrated regression parameters
    reg_params = load_calibrated_regression_parameters(
        db_path=DB_PATH,
        strategy_name=DEFAULT_STRATEGY_EQUITIES
    )
    calib_tp_pct = float(reg_params.get("rapid_tp_pct", TAKE_PROFIT_PCT_DEFAULT))
    calib_sl_pct = float(reg_params.get("stop_loss_pct", STOP_LOSS_PCT_DEFAULT))
    calib_dip_pct = float(reg_params.get("post_spike_dip_exit_pct", 2.0))
    calib_min_score = float(reg_params.get("min_catalyst_score", 0.65))
    logger.info(
        "Calibrated Parameters Loaded: Strategy=%s, RapidTP=+%.2f%%, DipExit=%.2f%%, StopLoss=-%.2f%%, MinScore=%.2f (Calibrated: %s, Default: %s)",
        reg_params.get("strategy_name"), calib_tp_pct, calib_dip_pct, calib_sl_pct, calib_min_score,
        reg_params.get("calibrated_at"), reg_params.get("is_default")
    )
    print(f"      [*] Calibrated Strategy [{reg_params.get('strategy_name')}]: MinScore={calib_min_score:.2f} | RapidTP=+{calib_tp_pct:.2f}% | DipExit={calib_dip_pct:.2f}% | StopLoss=-{calib_sl_pct:.2f}%")

    # Step 1: Collect RSS Feeds
    print("[1/6] Ingesting and parsing 29 global & financial news feeds...")
    new_articles = collect_feeds()
    print(f"      -> Ingested {new_articles} new articles.")
    logger.info("Feed collection finished: %d new articles.", new_articles)

    # Step 2: NLP Catalyst Extraction
    print("[2/6] Running NLP catalyst and sentiment analysis...")
    candidates = extract_catalysts(min_score=calib_min_score, include_processed=True)
    print(f"      -> Identified {len(candidates)} companies with active market catalysts (min_score >= {calib_min_score:.2f}).")
    logger.info("Extracted %d candidate companies from news memory.", len(candidates))

    # Step 3: Monitor Portfolio Status & Position PnL
    print("[3/6] Assessing real-time portfolio status & buying power...")
    bridge = RobinhoodBridge()
    options_bridge = Level2OptionsCampaignBridge(bridge=bridge, account_number="YOUR_RH_ACCOUNT_ID")
    monitor = PortfolioMonitor(bridge)
    portfolio = monitor.get_portfolio_status()

    total_val = portfolio["total_value"]
    equity_val = portfolio["equity_value"]
    options_val = float(portfolio.get("options_value", max(0.0, round(total_val - equity_val - portfolio["cash"], 4))))
    cash = portfolio["cash"]
    bp = portfolio["buying_power"]
    unsettled_val = float(portfolio.get("unsettled_funds", 0.0))
    unsettled_reinvested = float(portfolio.get("unsettled_reinvested", round(max(0.0, unsettled_val - cash), 2)))
    unsettled_unspent = float(portfolio.get("unsettled_unspent", round(min(max(0.0, cash), unsettled_val), 2)))
    positions = portfolio.get("positions", {})

    print(f"      Portfolio Total Value: ${total_val:.2f}")
    print(f"      Equity Holdings Value: ${equity_val:.2f}")
    print(f"      Options Value:         ${options_val:.2f}")
    print(f"      Spendable Cash / BP:   ${cash:.2f} / ${bp:.2f}")
    if unsettled_val > 0.0:
        print(f"      T+1 Unsettled Funds:   ${unsettled_val:.2f} (${unsettled_reinvested:.2f} Reinvested in Positions | ${unsettled_unspent:.2f} Unspent in Cash)")
    print(f"      Active Positions:      {list(positions.keys())}")
    for sym, pos in positions.items():
        print(f"        * {sym}: {pos['shares']:.1f} shs @ avg ${pos['avg_cost']:.2f} | Current: ${pos['current_price']:.2f} | PnL: ${pos['unrealized_pnl']:.2f} ({pos['unrealized_pnl_pct']:+.2f}%)")

    # Step 4: GPU Acceleration & Level 2 Microstructure on Existing Holdings
    print("[4/6] Executing GPU Monte Carlo simulations & Level 2 order book analysis...")
    gpu_engine = GPUQuantEngine()
    hw_info = gpu_engine.get_hardware_status()
    print(f"      -> Acceleration Engine: {hw_info['device_name']} (CUDA: {hw_info['has_cuda']})")

    executor = TradeExecutor(bridge)
    positions_closed = []

    # Retrieve experimental positions to isolate from core 14-day campaign exit logic
    experimental_symbols = set()
    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            rows = conn.execute("SELECT symbol FROM experimental_positions").fetchall()
            experimental_symbols = {r[0] for r in rows}
    except Exception:
        pass

    CORE_CAMPAIGN_SYMBOLS = {"WBD", "NVO", "MAT", "NU", "LEVI", "T", "QXO", "TIC"}
    # Dynamically pull any asset ever executed in trades table into core managed campaign
    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            traded = [r[0] for r in conn.execute("SELECT DISTINCT symbol FROM trades").fetchall() if r[0]]
        CORE_CAMPAIGN_SYMBOLS.update(traded)
    except Exception:
        pass

    TRANSFERRED_CAMPAIGN_SYMBOLS = {
        "RDW", "CRWD", "SPCX", "HLIO", "STDN", "OKLO", "GLW", "SMR",
        "LEU", "USAR", "QCOM", "ARM", "FISN", "LUNR", "NNE", "EDIT"
    }
    HIGH_BETA_SYMBOLS = {"OKLO", "SMR", "LEU", "RDW", "LUNR", "NNE", "STDN", "USAR", "QXO"}
    ALL_MANAGED_SYMBOLS = (CORE_CAMPAIGN_SYMBOLS | TRANSFERRED_CAMPAIGN_SYMBOLS | set(positions.keys())) - experimental_symbols

    weekend_recess = is_market_in_weekend_recess()
    if weekend_recess:
        print("      [*] Market in weekend recess (Friday 8 PM - Sunday 8 PM EDT). Real-time evaluation active; orders standing by for Sunday reopening.")

    # Check each position for take-profit or stop-loss
    for sym, pos in list(positions.items()):
        if sym in experimental_symbols:
            print(f"      Holding [{sym}] is isolated & managed by Experimental Fast-Tactical Engine. Skipping core exit evaluation.")
            continue
        if sym not in ALL_MANAGED_SYMBOLS:
            print(f"      Holding [{sym}] is external/unmanaged asset. Skipping core exit evaluation.")
            continue

        shares = float(pos["shares"])
        if shares <= 1e-6:
            continue

        curr_p = pos["current_price"]
        avg_cost = pos["avg_cost"]

        # Resolve cost basis: check position avg_cost, fallback to transferred_cost_baselines table
        if avg_cost <= 0.01:
            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    row = conn.execute("SELECT baseline_cost FROM transferred_cost_baselines WHERE symbol = ?", (sym,)).fetchone()
                if row and row[0] > 0.01:
                    avg_cost = float(row[0])
                    pos["avg_cost"] = avg_cost
                    pnl_pct = ((curr_p - avg_cost) / avg_cost) * 100.0
                    pos["unrealized_pnl_pct"] = pnl_pct
            except Exception:
                pass

        if avg_cost <= 0.01:
            print(f"      Holding [{sym}] has invalid/zero cost basis (${avg_cost:.2f}). Skipping.")
            continue
        pnl_pct = pos["unrealized_pnl_pct"]

        # Track high watermark peak price for true trailing stop calculation
        peak_p = update_and_get_position_high(DB_PATH, sym, curr_p, avg_cost)

        # Check cross-asset options awareness and display net delta
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_o:
                conn_o.execute("PRAGMA busy_timeout=30000;")
                opt_rows = conn_o.execute("SELECT option_type, strike, quantity, delta FROM options_positions WHERE symbol = ? AND quantity > 0", (sym,)).fetchall()
            for opt_t, opt_s, opt_q, opt_d in opt_rows:
                net_delta = shares + (opt_d * 100.0 * opt_q if opt_d is not None else 0.0)
                print(f"      [Cross-Asset Risk Netting] Holding [{sym}] has active {opt_q}x ${opt_s:.2f} {opt_t.upper()} (Opt Delta: {opt_d:+.2f} | Net Delta: {net_delta:+.2f}). Synthetic collar active.")
        except Exception:
            pass

        # Run 1,000,000-path simulation for holding
        mc = gpu_engine.simulate_merton_jump_diffusion(
            current_price=curr_p,
            annual_volatility=0.45 if sym in HIGH_BETA_SYMBOLS else 0.35,
            drift=0.22 if sym in HIGH_BETA_SYMBOLS else 0.16,
            jump_intensity=3.5 if sym in HIGH_BETA_SYMBOLS else 2.5,
            jump_mean=0.05 if sym in HIGH_BETA_SYMBOLS else 0.03,
            jump_std=0.09 if sym in HIGH_BETA_SYMBOLS else 0.07,
            days=14,
            num_paths=1_000_000 if hw_info["has_cuda"] else 100_000
        )

        # Rapid Profit-Lock & Dynamic Target Hierarchy (bound to calibrated parameters)
        beta_tp_ratio = 6.8 / 5.2
        beta_sl_ratio = 7.0 / 6.0
        tp_pct = round(calib_tp_pct * beta_tp_ratio, 2) if sym in HIGH_BETA_SYMBOLS else calib_tp_pct
        sl_pct = round(calib_sl_pct * beta_sl_ratio, 2) if sym in HIGH_BETA_SYMBOLS else calib_sl_pct

        tp_target_price = round(avg_cost * (1.0 + (tp_pct / 100.0)), 2)
        trailing_stop_floor = round(peak_p * (1.0 - (sl_pct / 100.0)), 2)

        # Apply 4-tier monotonic rapid profit-lock stop ratchet (widened so winners are not choked at +0.20%)
        gain_frac = (max(curr_p, peak_p) - avg_cost) / avg_cost if avg_cost > 0 else 0.0
        if gain_frac >= 0.085:
            ratchet_stop = round(max(avg_cost * 1.060, peak_p * 0.986), 2)
            trailing_stop_floor = max(trailing_stop_floor, min(ratchet_stop, round(curr_p - 0.01, 2)))
        elif gain_frac >= 0.060:
            ratchet_stop = round(max(avg_cost * 1.038, peak_p * 0.984), 2)
            trailing_stop_floor = max(trailing_stop_floor, min(ratchet_stop, round(curr_p - 0.01, 2)))
        elif gain_frac >= 0.042:
            ratchet_stop = round(max(avg_cost * 1.022, peak_p * 0.980), 2)
            trailing_stop_floor = max(trailing_stop_floor, min(ratchet_stop, round(curr_p - 0.01, 2)))
        elif gain_frac >= 0.028:
            ratchet_stop = round(max(avg_cost * 1.010, peak_p * 0.978), 2)
            trailing_stop_floor = max(trailing_stop_floor, min(ratchet_stop, round(curr_p - 0.01, 2)))

        # Post-Spike Dip Exit ("Ride the Hype" exhaustion exit calculation)
        peak_gain_pct = ((peak_p - avg_cost) / avg_cost) * 100.0 if avg_cost > 0 else 0.0
        hwm_activation_pct = max(2.8, calib_tp_pct * 0.55)
        eff_dip_pct = max(2.2, calib_dip_pct)
        dip_from_peak_pct = ((peak_p - curr_p) / peak_p) * 100.0 if peak_p > 0 else 0.0
        is_post_spike_dip = (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= eff_dip_pct and curr_p >= avg_cost * 1.010)

        print(f"      Holding [{sym:<5}] 1M-Path Sim: Expected 14D: ${mc['expected_price']:>7.2f} | P(10%): {mc['upside_probabilities']['prob_touch_10pct']*100:>5.1f}% | Peak: ${peak_p:>7.2f} | Floor: ${trailing_stop_floor:>7.2f} | Target: ${tp_target_price:>7.2f} | PnL: {pnl_pct:>+6.2f}%")

        # Check exit triggers (only execute trades during active market hours)
        should_sell = False
        is_trim = False
        signal_trim_shares = 0.0
        sell_reason = ""

        # 1. Micro-dust liquidation check (< $5.00 position value)
        holding_val = shares * curr_p
        if 0.0001 < holding_val < 5.0:
            should_sell = True
            is_trim = False
            sell_reason = f"Automated Micro-Dust Liquidation: position value ${holding_val:.2f} < $5.00 threshold to consolidate capital into top Kelly compounders"

        # 2. Check Q-Lab dynamic capital harvester signals
        if not should_sell:
            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_h:
                    conn_h.execute("PRAGMA busy_timeout=30000;")
                    h_row = conn_h.execute("""
                        SELECT action_signal, dynamic_tp, dynamic_sl, unrealized_pnl_pct, recirculation_destination,
                               target_trim_shares, expected_cash_released, sharpe_rank, distance_to_tp_pct
                        FROM qlab_harvest_signals 
                        WHERE symbol = ? 
                        ORDER BY id DESC LIMIT 1
                    """, (sym,)).fetchone()
                if h_row:
                    h_action, h_tp, h_sl, h_pnl_pct, h_recirc, h_trim_shs, h_exp_cash, h_sharpe, h_dist_tp = h_row
                    h_tp = float(h_tp or 0.0)
                    h_sl = float(h_sl or 0.0)
                    h_pnl_pct = float(h_pnl_pct or 0.0)
                    h_dist_tp = float(h_dist_tp or 999.0)
                    signal_trim_shares = float(h_trim_shs or 0.0)
                    h_exp_cash = float(h_exp_cash or 0.0)

                    if h_action == "HARVEST_TAKE_PROFIT" and pnl_pct >= 3.0:
                        should_sell = True
                        is_trim = False
                        sell_reason = f"Q-Lab Dynamic Harvester Take-Profit Triggered! PnL: +{pnl_pct:.2f}%, curr ${curr_p:.2f} >= dyn TP ${h_tp:.2f} (Dest: {h_recirc})"
                    elif h_action == "STOP_LOSS_EXIT" and curr_p <= h_sl:
                        should_sell = True
                        is_trim = False
                        sell_reason = f"Q-Lab Dynamic Harvester Stop-Loss Triggered! PnL: {pnl_pct:.2f}%, curr ${curr_p:.2f} <= dyn SL ${h_sl:.2f}"
                    elif h_action == "APPROACHING_TARGET" and h_dist_tp <= 2.0 and pnl_pct >= 3.0:
                        should_sell = True
                        is_trim = True
                        if signal_trim_shares <= 0.0:
                            signal_trim_shares = float(max(1, math.floor(shares * 0.40))) if shares >= 2.0 else (0.5 if shares == 1.0 else round(shares * 0.40, 4))
                            h_exp_cash = round(signal_trim_shares * curr_p, 2)
                        sell_reason = f"Q-Lab Dynamic Harvester Approaching-Target Trim: PnL +{pnl_pct:.2f}%, within {h_dist_tp:.2f}% of TP ${h_tp:.2f}. Trimming {signal_trim_shares} shs to release ~${h_exp_cash:.2f} (Dest: {h_recirc})."
                    elif h_action == "TRIM_LOWER_SHARPE" and pnl_pct >= 3.0:
                        should_sell = True
                        is_trim = True
                        if signal_trim_shares <= 0.0:
                            signal_trim_shares = float(max(1, math.floor(shares * 0.35))) if shares >= 2.0 else (0.5 if shares == 1.0 else round(shares * 0.35, 4))
                            h_exp_cash = round(signal_trim_shares * curr_p, 2)
                        sell_reason = f"Q-Lab Dynamic Harvester Lower-Sharpe Capital Trim: Sharpe rank {h_sharpe:.2f}. Trimming {signal_trim_shares} shs to release ~${h_exp_cash:.2f} (Dest: {h_recirc})."
                    elif h_action == "TRIM_STAGNANT_CAPITAL" and pnl_pct >= 3.0:
                        should_sell = True
                        is_trim = True
                        if signal_trim_shares <= 0.0:
                            signal_trim_shares = float(max(1, math.floor(shares * 0.33))) if shares >= 2.0 else round(shares * 0.33, 4)
                            h_exp_cash = round(signal_trim_shares * curr_p, 2)
                        sell_reason = f"Q-Lab Dynamic Harvester Stagnant Capital Pruning Triggered! Low efficiency score, trimming {signal_trim_shares} shs to release ~${h_exp_cash:.2f} (Dest: {h_recirc})"
            except Exception as e:
                logger.warning(f"Error querying qlab_harvest_signals for {sym}: {e}")

        # 3. Check OSINT Radar active risk veto
        if not should_sell:
            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_osint:
                    conn_osint.execute("PRAGMA busy_timeout=30000;")
                    osint_row = conn_osint.execute("""
                        SELECT risk_veto, veto_reason, composite_bias 
                        FROM osint_radar_signals 
                        WHERE symbol = ? 
                        ORDER BY id DESC LIMIT 1
                    """, (sym,)).fetchone()
                if osint_row and osint_row[0] == 1:
                    should_sell = True
                    is_trim = False
                    sell_reason = f"OSINT Radar Risk Veto Activated: {osint_row[1]} (Bias: {osint_row[2]:+.2f})"
            except Exception as e:
                logger.warning(f"Error querying osint_radar_signals for {sym}: {e}")

        # 4. Trailing Stop / Simulation Targets (only during active trading sessions)
        if not weekend_recess and not should_sell:
            if curr_p >= tp_target_price or pnl_pct >= tp_pct:
                should_sell = True
                is_trim = False
                sell_reason = f"Calibrated Rapid Take-Profit achieved! PnL: +{pnl_pct:.2f}%, curr ${curr_p:.2f} >= target ${tp_target_price:.2f} (Calib TP: +{tp_pct:.1f}%)"
            elif is_post_spike_dip:
                should_sell = True
                is_trim = False
                sell_reason = f"Post-Spike Dip Exit triggered! Peak: +{peak_gain_pct:.2f}%, dip: {dip_from_peak_pct:.2f}% >= {calib_dip_pct:.2f}%, locked PnL: +{pnl_pct:.2f}%"
            elif curr_p <= trailing_stop_floor or pnl_pct <= -sl_pct:
                should_sell = True
                is_trim = False
                sell_reason = f"Calibrated Trailing Stop-Loss triggered! PnL: {pnl_pct:.2f}%, curr ${curr_p:.2f} <= floor ${trailing_stop_floor:.2f} (Calib SL: -{sl_pct:.1f}%)"

        if should_sell:
            if weekend_recess:
                print(f"      [RECESSED] Exit/trim signal triggered for {sym} ({sell_reason}), but market is in weekend recess. Order placement halted until Sunday 8:00 PM EDT reopening.")
                continue

            if is_trim and signal_trim_shares > 0:
                raw_shares = min(shares, signal_trim_shares)
            else:
                raw_shares = shares

            session = get_current_market_session()
            if session in ("extended_hours", "all_day_hours"):
                exec_shares = int(math.floor(raw_shares))
            else:
                is_raw_frac = (0.0 < raw_shares < 1.0) or (abs(raw_shares - round(raw_shares)) >= 1e-6)
                exec_shares = round(raw_shares, 6) if is_raw_frac else int(round(raw_shares))

            if exec_shares <= 0:
                print(f"      [HOLD] Trim of {sym} requires fractional execution ({raw_shares:.4f} shs); held for regular market hours.")
                continue

            # Fetch fresh quote for uncrossed limit price (pegged to bid, <= $0.05 spread guard)
            limit_sell_px = round(curr_p * 0.998, 2)
            quote_cleared = True
            quote_obj = None
            try:
                q_res = bridge.call_tool("get_equity_quotes", {"symbols": [sym]})
                q_data = q_res.get("structuredContent", {}).get("data", {}) if q_res else {}
                for r in q_data.get("results", []):
                    q = r.get("quote", {})
                    if q.get("symbol") == sym:
                        quote_obj = q
                        bid_p = float(q.get("bid_price") or 0.0)
                        ask_p = float(q.get("ask_price") or 0.0)
                        if bid_p > 0:
                            limit_sell_px = max(bid_p, limit_sell_px)
                        if session in ("extended_hours", "all_day_hours"):
                            if bid_p <= 0 or ask_p < bid_p:
                                print(f"      [SPREAD GUARD HOLD] Crossed or invalid quote for {sym} (Bid: ${bid_p:.2f}, Ask: ${ask_p:.2f}). Sell held.")
                                quote_cleared = False
                            elif (ask_p - bid_p) > 0.05 + 1e-6:
                                print(f"      [SPREAD GUARD HOLD] Wide spread on {sym}: ${ask_p - bid_p:.2f} > $0.05 in {session} (Bid: ${bid_p:.2f}, Ask: ${ask_p:.2f}). Sell held.")
                                quote_cleared = False
            except Exception as e:
                logger.warning(f"Error fetching quote for spread guard on {sym}: {e}")

            if not quote_cleared:
                continue

            print(f"\n>>> EXECUTING HARVEST/EXIT TRADE ({session}):")
            print(f"    Symbol:     {sym}")
            print(f"    Type:       {'PARTIAL TRIM' if is_trim else 'FULL EXIT'}")
            print(f"    Shares:     {exec_shares} (out of {shares:.4f} held)")
            print(f"    Exit Price: ${limit_sell_px:.2f}")
            print(f"    Reason:     {sell_reason}")
            sell_order = executor.execute_sell(sym, exec_shares, limit_sell_px, rationale=sell_reason, quote=quote_obj)
            if sell_order and sell_order.get("state") in ["filled", "partially_filled", "confirmed", "queued", "unconfirmed", "pending"]:
                recon = reconcile_sell_order_watermark(
                    db_path=DB_PATH,
                    symbol=sym,
                    held_shares=shares,
                    sell_order=sell_order,
                    fallback_exec_shares=exec_shares,
                )
                sell_state = recon["state"]
                filled_qty = recon["filled_qty"]
                remaining_shares = recon["remaining_shares"]
                if sell_state in ("filled", "partially_filled") and filled_qty > 0.0:
                    positions_closed.append(sell_order)
                    fill_px = float(sell_order.get("average_price") or sell_order.get("fill_price") or limit_sell_px)
                    cash += (filled_qty * fill_px)
                if recon["watermark_deleted"]:
                    print(f"      [WATERMARK CLEARED] Confirmed fill closed all {filled_qty:.4f} shares of {sym}.")
                else:
                    print(
                        f"      [WATERMARK PRESERVED] Sell order state='{sell_state}' (filled={filled_qty:.4f}, "
                        f"remaining={remaining_shares:.4f}); peak watermark ${peak_p:.2f} preserved until confirmed zero shares."
                    )

    # Fix Stale Buying Power Bug: Refresh portfolio and authoritative unleveraged buying power if any sells took place
    if positions_closed:
        portfolio = monitor.get_portfolio_status()
        cash = portfolio["cash"]
        bp = float(portfolio.get("buying_power", cash))
        try:
            p_res = bridge.call_tool("get_portfolio", {"account_number": "YOUR_RH_ACCOUNT_ID"})
            p_data = p_res.get("structuredContent", {}).get("data", {}) if p_res else {}
            bp_dict = p_data.get("buying_power", {})
            if isinstance(bp_dict, dict):
                bp = float(bp_dict.get("unleveraged_buying_power") or bp_dict.get("buying_power") or bp)
        except Exception:
            pass
        positions = portfolio.get("positions", {})
        print(f"      [CASH RECIRCULATED] Cleared Unleveled Buying Power updated to: ${bp:.2f}")

    # Step 4b: Level 2 Options Lifecycle Exits & 3:00 PM Expiration Defense
    print("[4b/6] Evaluating active options positions (3:00 PM 0-DTE defense, +30%/+38% TP, HWM lock, -30% stop)...")
    is_options_open, current_et_decimal, options_session = options_bridge.get_market_hours_session()
    if is_options_open:
        try:
            opt_closed = options_bridge.evaluate_active_options_exits(
                current_et=current_et_decimal,
                broker_tool_caller=bridge.call_tool
            )
            if opt_closed:
                positions_closed.extend(opt_closed)
                portfolio = monitor.get_portfolio_status()
                bp = float(portfolio.get("buying_power", portfolio["cash"]))
                freed_opt_cash = sum(float(c.get("cash_freed", 0.0)) for c in opt_closed)
                print(f"      [OPTIONS CASH RELEASED] Freed ${freed_opt_cash:.2f}. Updated BP: ${bp:.2f}")
        except Exception as e:
            logger.warning(f"Error in Step 4b options exit evaluation: {e}")
    else:
        print(f"      [*] Options market outside regular hours (session={options_session}, ET={current_et_decimal:.2f}). Options exits standing by.")

    # Step 5: Quantitative & Probabilistic Screening for Opportunities
    print("[5/6] Executing quantitative & probabilistic model evaluation...")
    screened = analyze_candidates(candidates, include_market_watchlists=True)
    print(f"      -> Quant model evaluated {len(screened)} candidate stocks.")

    for s in screened[:5]:
        print(f"      * [{s['symbol']}] Score: {s['composite_score']} | P(15%): {s['prob_15pct']*100:.1f}% | Px: ${s['price']} | VolSurge: {s['vol_ratio']}x | GPU Target: ${s['gpu_take_profit']}")

    # Step 5b: Level 2 Options Live Radar Scanner & Candidate Ranking
    print("[5b/6] Scanning live option chains for catalyst momentum & high-delta trend calls...")
    options_candidates = []
    if not weekend_recess:
        try:
            ofi_map = {}
            for c_info in candidates:
                sym_c = c_info.get("symbol") or c_info.get("ticker")
                if sym_c:
                    ofi_map[sym_c] = float(c_info.get("ofi", 0.35 if float(c_info.get("sentiment", 0.0)) > 0 else -0.35))

            kelly_candidates = [
                {"symbol": s["symbol"], "kelly_fraction": float(s.get("composite_score", 0.5)) / 100.0}
                for s in screened if s.get("symbol") in KELLY_LEADERS_UNIVERSE or float(s.get("prob_15pct", 0.0)) > 0.50
            ]
            if not kelly_candidates:
                kelly_candidates = [{"symbol": sym, "kelly_fraction": 0.25} for sym in ["LW", "CRWD", "DIS", "WFC"]]

            options_candidates = options_bridge.scan_and_rank_opportunities(
                catalyst_candidates=candidates,
                kelly_stocks=kelly_candidates,
                buying_power=bp,
                ofi_data=ofi_map,
                top_n=3
            )
            if options_candidates:
                for oc in options_candidates:
                    print(f"      * [{oc.get('symbol')} ${oc.get('strike', 0):.2f} {oc.get('option_type', 'CALL').upper()}] DTE: {oc.get('dte')} | POP: {float(oc.get('pop', 0.6))*100:.1f}% | EV: ${float(oc.get('expected_value', 10.0)):.2f} | Score: {float(oc.get('rank_score', 0.0)):.2f}")
            else:
                print(f"      [*] Options scanner: 0 candidates matching strict dual-horizon criteria.")
        except Exception as e:
            logger.warning(f"Error in Step 5b options scanning: {e}")


    # Step 6: Capital Deployment & High-Conviction Trade Execution
    print("[6/6] Assessing capital deployment and execution criteria...")
    risk_mgr = RiskManager(max_position_pct=0.45, stop_loss_pct=calib_sl_pct / 100.0, take_profit_pct=calib_tp_pct / 100.0)

    trade_executed = None
    existing_symbols = set(positions.keys())
    closed_in_cycle = {p.get("symbol") for p in positions_closed if isinstance(p, dict) and p.get("symbol")}
    recent_sells = set()
    try:
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_trades:
            conn_trades.execute("PRAGMA busy_timeout=30000;")
            cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            tables = {r[0] for r in conn_trades.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

            # 1. Core equity sells in trades table
            if "trades" in tables:
                tr_cols = {r[1] for r in conn_trades.execute("PRAGMA table_info(trades)").fetchall()}
                if "last_trade_time" in tr_cols:
                    rows_core = conn_trades.execute(
                        "SELECT DISTINCT symbol FROM trades WHERE side = 'sell' AND (REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ? OR REPLACE(REPLACE(last_trade_time, ' ', 'T'), 'Z', '+00:00') >= ?)",
                        (cutoff_24h, cutoff_24h)
                    ).fetchall()
                else:
                    rows_core = conn_trades.execute(
                        "SELECT DISTINCT symbol FROM trades WHERE side = 'sell' AND REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ?",
                        (cutoff_24h,)
                    ).fetchall()
                recent_sells.update(r[0] for r in rows_core if r[0])

            # 2. Experimental tactical sells in experimental_trades table
            if "experimental_trades" in tables:
                try:
                    et_cols = {r[1] for r in conn_trades.execute("PRAGMA table_info(experimental_trades)").fetchall()}
                    if "closed_at" in et_cols:
                        rows_exp = conn_trades.execute(
                            "SELECT DISTINCT symbol FROM experimental_trades WHERE side = 'sell' AND (REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ? OR REPLACE(REPLACE(closed_at, ' ', 'T'), 'Z', '+00:00') >= ?)",
                            (cutoff_24h, cutoff_24h)
                        ).fetchall()
                    else:
                        rows_exp = conn_trades.execute(
                            "SELECT DISTINCT symbol FROM experimental_trades WHERE side = 'sell' AND REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ?",
                            (cutoff_24h,)
                        ).fetchall()
                    recent_sells.update(r[0] for r in rows_exp if r[0])
                except Exception as e_exp:
                    logger.debug("24h anti-churn experimental_trades query skipped: %s", e_exp)

            # 3. Closed options positions in options_trades table
            if "options_trades" in tables:
                try:
                    ot_cols = {r[1] for r in conn_trades.execute("PRAGMA table_info(options_trades)").fetchall()}
                    if "closed_at" in ot_cols:
                        rows_opt = conn_trades.execute(
                            "SELECT DISTINCT symbol FROM options_trades WHERE (position_effect = 'close' OR side = 'sell') AND (REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ? OR REPLACE(REPLACE(closed_at, ' ', 'T'), 'Z', '+00:00') >= ?)",
                            (cutoff_24h, cutoff_24h)
                        ).fetchall()
                    else:
                        rows_opt = conn_trades.execute(
                            "SELECT DISTINCT symbol FROM options_trades WHERE (position_effect = 'close' OR side = 'sell') AND REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00') >= ?",
                            (cutoff_24h,)
                        ).fetchall()
                    recent_sells.update(r[0] for r in rows_opt if r[0])
                except Exception as e_opt:
                    logger.debug("24h anti-churn options_trades query skipped: %s", e_opt)
    except Exception as e:
        logger.warning(f"Error querying recent trades for 24h anti-churn: {e}")
    disallowed_buy_symbols = existing_symbols | closed_in_cycle | recent_sells

    # Reserve exclusively for the Experimental Fast Tactical Segment ($180 total allocated budget)
    # The tactical segment is self-funding upon position exits.
    # We only reserve cash if the 3 tactical slots are not full AND uninvested budget remains.
    uninvested_exp_reserve, deployable_core_cash = get_tactical_experimental_reserve(DB_PATH, bp)

    # Enforce proportional 1/3 continuation padding (max($1,000, 33.33% * total_val)) on real liquidatable assets
    continuation_padding_usd = round(max(1000.0, total_val / 3.0), 2)
    real_liquidatable_assets = round(max(0.0, equity_val) + max(0.0, cash), 2)
    hard_options_liq_cap = round(max(0.0, min(total_val - continuation_padding_usd, real_liquidatable_assets - continuation_padding_usd)), 2)
    rem_options_liq_headroom = round(max(0.0, hard_options_liq_cap - options_val), 2)

    # Evaluate dynamic capital harvester signals for priority shortfall liquidity release
    # Supports both regular equity entries (when deployable_core_cash < $50) and high-conviction Level 2 options entries (when deployable_core_cash < $110)
    target_entry_capital = 150.0
    needs_equity_liquidity = (deployable_core_cash < 50.0 and bool(screened))
    needs_options_liquidity = (is_options_open and bool(options_candidates) and deployable_core_cash < 110.0 and rem_options_liq_headroom >= 100.0)
    if not weekend_recess and (needs_equity_liquidity or needs_options_liquidity):
        shortfall = target_entry_capital - deployable_core_cash
        if needs_options_liquidity and not needs_equity_liquidity:
            shortfall = min(shortfall, rem_options_liq_headroom)
        print(f"      [*] Deployable cash (${deployable_core_cash:.2f}) below optimal entry target (${target_entry_capital:.2f}). Shortfall: ${shortfall:.2f}.")
        print(f"      [*] Evaluating Dynamic Capital Harvester signals for priority liquidity release...")

        harvest_candidates = []
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_realloc:
                conn_realloc.execute("PRAGMA busy_timeout=30000;")
                rows = conn_realloc.execute("""
                    SELECT symbol, action_signal, distance_to_tp_pct, sharpe_rank, target_trim_shares, current_price, recirculation_destination
                    FROM qlab_harvest_signals
                    WHERE action_signal IN ('APPROACHING_TARGET', 'TRIM_LOWER_SHARPE', 'TRIM_STAGNANT_CAPITAL')
                    ORDER BY id DESC
                """).fetchall()

            seen_syms = set()
            raw_sigs = []
            for r in rows:
                sym_h, act_h, dist_h, s_rank_h, trim_shs_h, px_h, recirc_h = r
                if sym_h in positions and sym_h not in seen_syms and sym_h not in disallowed_buy_symbols:
                    seen_syms.add(sym_h)
                    raw_sigs.append({
                        "symbol": sym_h,
                        "action_signal": act_h,
                        "distance_to_tp_pct": float(dist_h or 0.0),
                        "sharpe_rank": float(s_rank_h or 0.5),
                        "target_trim_shares": float(trim_shs_h or 0.0),
                        "current_price": float(px_h or positions[sym_h]["current_price"]),
                        "recirculation_destination": recirc_h
                    })

            harvest_candidates = prioritize_harvest_candidates_for_shortfall(raw_sigs)
        except Exception as e:
            logger.warning(f"Error querying harvest signals for liquidity release: {e}")

        # Execute priority trims to satisfy shortfall
        shortfall_trims_executed = False
        for hc in harvest_candidates:
            if shortfall <= 0:
                break
            h_sym = hc["symbol"]
            h_pos = positions.get(h_sym, {})
            trim_res = should_trim_for_liquidity(
                h_sym, shortfall, hc, h_pos, get_current_market_session()
            )
            if trim_res.should_trim and trim_res.trim_shares > 0:
                trim_shs = trim_res.trim_shares
                limit_px = round(h_pos["current_price"] * 0.998, 2)
                session = get_current_market_session()
                spread_cleared = True
                quote_obj = None
                try:
                    q_res = bridge.call_tool("get_equity_quotes", {"symbols": [h_sym]})
                    q_data = q_res.get("structuredContent", {}).get("data", {}) if q_res else {}
                    for r in q_data.get("results", []):
                        q = r.get("quote", {})
                        if q.get("symbol") == h_sym:
                            quote_obj = q
                            bid_p = float(q.get("bid_price") or 0.0)
                            ask_p = float(q.get("ask_price") or 0.0)
                            if bid_p > 0:
                                limit_px = max(bid_p, limit_px)
                            if session in ("extended_hours", "all_day_hours"):
                                if bid_p <= 0 or ask_p < bid_p or (ask_p - bid_p) > 0.05 + 1e-6:
                                    print(f"      [SPREAD GUARD HOLD] Shortfall trim on {h_sym} held: spread ${ask_p - bid_p:.2f} > $0.05 in {session}.")
                                    spread_cleared = False
                except Exception:
                    pass

                if not spread_cleared:
                    continue

                print(f"\n>>> LIQUIDITY RELEASE HARVEST: Trimming {trim_shs} shs of {h_sym} ({hc['action_signal']}) to fund entry...")
                t_order = executor.execute_sell(h_sym, trim_shs, limit_px, rationale=f"Dynamic Capital Reallocation to satisfy ${shortfall:.2f} shortfall", quote=quote_obj)
                if t_order and t_order.get("state") in ["filled", "confirmed", "queued", "unconfirmed", "pending"]:
                    positions_closed.append(t_order)
                    shortfall_trims_executed = True
                    exp_released = trim_res.expected_cash
                    shortfall -= exp_released
                    if trim_shs >= (h_pos["shares"] - 1e-5):
                        try:
                            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                                conn.execute("PRAGMA busy_timeout=30000;")
                                conn.execute("DELETE FROM position_highs WHERE symbol = ?", (h_sym,))
                                conn.commit()
                        except Exception:
                            pass
                    print(f"      [LIQUIDITY RELEASED] ~${exp_released:.2f} freed from {h_sym}. Remaining shortfall: ${max(0.0, shortfall):.2f}.")

        # Refresh buying power if shortfall trims executed
        if shortfall_trims_executed:
            portfolio = monitor.get_portfolio_status()
            cash = portfolio["cash"]
            bp = float(portfolio.get("buying_power", cash))
            try:
                p_res = bridge.call_tool("get_portfolio", {"account_number": "YOUR_RH_ACCOUNT_ID"})
                p_data = p_res.get("structuredContent", {}).get("data", {}) if p_res else {}
                bp_dict = p_data.get("buying_power", {})
                if isinstance(bp_dict, dict):
                    bp = float(bp_dict.get("unleveraged_buying_power") or bp_dict.get("buying_power") or bp)
            except Exception:
                pass
            positions = portfolio.get("positions", {})
            deployable_core_cash = max(0.0, bp - uninvested_exp_reserve)
            print(f"      [REALLOCATION COMPLETE] New Deployable Cash: ${deployable_core_cash:.2f}")

    # Step 6b: Level 2 Options Capital Deployment (Regular Market Hours Only)
    options_trade_executed = None
    eligible_options_candidates = [
        oc for oc in options_candidates
        if oc.get("symbol") not in disallowed_buy_symbols
    ]
    if is_options_open and not weekend_recess and eligible_options_candidates and deployable_core_cash >= 100.0:
        top_opt = eligible_options_candidates[0]
        try:
            is_alloc_approved, opt_qty, opt_debit, alloc_reason = options_bridge.compute_quarter_kelly_allocation(
                candidate=top_opt,
                available_cash=deployable_core_cash,
                equity=total_val,
                unsettled_funds=unsettled_val,
                is_limited_margin=True,
                high_confidence=(float(top_opt.get("pop", 0.0)) >= 0.58),
                real_liquidatable_assets=real_liquidatable_assets,
                current_options_loss=options_val
            )
            if (
                is_alloc_approved
                and opt_qty > 0
                and opt_debit >= 100.0
                and opt_debit <= rem_options_liq_headroom
                and (real_liquidatable_assets - opt_debit) >= continuation_padding_usd
            ):
                opt_limit_price = float(top_opt.get("ask", top_opt.get("ask_price", top_opt.get("mark", 1.0))))
                opt_res = options_bridge.execute_pretrade_simulation_and_order(
                    candidate=top_opt,
                    quantity=opt_qty,
                    limit_price=opt_limit_price,
                    broker_tool_caller=bridge.call_tool
                )
                if opt_res and opt_res.get("state") in ("confirmed", "filled", "queued", "partially_filled"):
                    options_trade_executed = opt_res
                    deployable_core_cash = max(0.0, deployable_core_cash - opt_debit)
                    print(f"      [OPTIONS DEPLOYED] Executed Level 2 option on {top_opt.get('symbol')}. Outlay: ${opt_debit:.2f}. Remaining core cash for equities: ${deployable_core_cash:.2f}")
                else:
                    print(f"      [OPTIONS ORDER BLOCKED] Reason: {opt_res.get('reason') if opt_res else 'Unknown'}")
            else:
                print(f"      [OPTIONS SIZING] Quarter-Kelly: {alloc_reason}")
        except Exception as e:
            logger.warning(f"Error in Step 6b options execution: {e}")

    # Find the top candidate that we don't already hold using core deployable cash
    if weekend_recess:

        print(f"      [*] Market in weekend recess. Capital preserved (${cash:.2f}); new buying orders standing by for Sunday 8 PM EDT reopening.")
    elif deployable_core_cash >= 1.50:
        candidate_bought = False
        for candidate in screened:
            sym = candidate["symbol"]
            if sym in disallowed_buy_symbols:
                if sym in closed_in_cycle or sym in recent_sells:
                    print(f"      [COOLDOWN] Candidate {sym} skipped: 24-Hour Anti-Churn Rule active (exited within 24h or current cycle).")
                continue

            # Check OSINT Radar active risk veto before buying
            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_osint:
                    conn_osint.execute("PRAGMA busy_timeout=30000;")
                    osint_row = conn_osint.execute("""
                        SELECT risk_veto, veto_reason FROM osint_radar_signals WHERE symbol = ? ORDER BY id DESC LIMIT 1
                    """, (sym,)).fetchone()
                if osint_row and osint_row[0] == 1:
                    print(f"      [OSINT VETO] Candidate {sym} blocked by OSINT intelligence: {osint_row[1]}")
                    continue
            except Exception:
                pass

            eval_result = risk_mgr.evaluate_order(portfolio, candidate, target_allocation_usd=min(deployable_core_cash * 0.98, 150.0))
            if eval_result.get("allowed") and eval_result.get("shares", 0) > 0:
                session = get_current_market_session()
                raw_shares = eval_result["shares"]
                if session in ("extended_hours", "all_day_hours"):
                    shares = int(math.floor(raw_shares))
                    if shares < 1:
                        print(f"      [HOLD] Candidate {sym} requires fractional purchase ({raw_shares:.4f} shs) in {session}; held for regular market hours.")
                        continue
                else:
                    shares = raw_shares

                px = eval_result["price"]
                cost = round(shares * px, 2)

                # Off-hours spread guard check
                candidate_quote = None
                if session in ("extended_hours", "all_day_hours"):
                    bid_px = float(candidate.get("bid") or candidate.get("bid_price") or 0.0)
                    ask_px = float(candidate.get("ask") or candidate.get("ask_price") or 0.0)
                    if bid_px <= 0 or ask_px <= 0:
                        try:
                            q_res = bridge.call_tool("get_equity_quotes", {"symbols": [sym]})
                            q_data = q_res.get("structuredContent", {}).get("data", {}) if q_res else {}
                            for r in q_data.get("results", []):
                                q = r.get("quote", {})
                                if q.get("symbol") == sym:
                                    candidate_quote = q
                                    bid_px = float(q.get("bid_price") or 0.0)
                                    ask_px = float(q.get("ask_price") or 0.0)
                        except Exception:
                            pass
                    else:
                        candidate_quote = {"symbol": sym, "bid_price": bid_px, "ask_price": ask_px}
                    if bid_px <= 0 or ask_px <= 0 or ask_px < bid_px or (ask_px - bid_px) > 0.05 + 1e-6:
                        print(f"      [SPREAD GUARD REJECT] Candidate {sym} spread (${ask_px - bid_px:.2f}) > $0.05 during {session}. Skipping.")
                        continue

                rationale = f"Composite score {candidate['composite_score']}, GPU P(15%) {candidate['prob_15pct']*100:.1f}%, Volume Surge {candidate['vol_ratio']}x, Target ${candidate['gpu_take_profit']}"

                print(f"\n>>> EXECUTING HIGH-CONVICTION TRADE ({session}):")
                print(f"    Symbol:      {sym}")
                print(f"    Shares:      {shares}")
                print(f"    Price:       ${px:.2f}")
                print(f"    Total Cost:  ${cost:.2f}")
                print(f"    Stop-Loss:   ${eval_result['stop_loss']:.2f}")
                print(f"    Take-Profit: ${eval_result['take_profit']:.2f}")
                print(f"    Rationale:   {rationale}")

                order = executor.execute_buy(sym, shares, px, rationale=rationale, quote=candidate_quote)
                trade_executed = order
                candidate_bought = True
                logger.info("Trade executed: %s, %s shares @ $%.2f", sym, str(shares), px)
                break
            else:
                logger.info("Candidate %s passed over: %s", sym, eval_result.get("reason"))

        # If no unheld candidate was affordable, check QTPO Kelly optimal assets for capital recirculation
        if not candidate_bought and deployable_core_cash >= 5.00:
            print(f"      [*] Checking QTPO Kelly compounding candidates for deployable cash (${deployable_core_cash:.2f})...")
            kelly_targets = []
            opt_puts = set()
            try:
                with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cur = conn.cursor()
                    k_rows = cur.execute("SELECT top_holding, top_weight FROM qlab_portfolio_optimization ORDER BY id DESC LIMIT 10").fetchall()
                    opt_puts = {r[0] for r in cur.execute("SELECT symbol FROM options_positions WHERE option_type = 'put' AND quantity > 0").fetchall()}
                for kr in k_rows:
                    if kr[0] and kr[0] not in ("IONQ", "UBER", "MARA", "NONE"):
                        if kr[0] not in opt_puts:
                            kelly_targets.append(kr[0])
                        else:
                            print(f"      [Cross-Asset Awareness] Skipping Kelly candidate {kr[0]}: Active Put option protection present.")
            except Exception as e:
                logger.warning("Error fetching QTPO Kelly targets: %s", e)

            # Prioritize top QTPO Kelly compounders from real empirical optimization
            target_pool = [k for k in kelly_targets if k not in ("IONQ", "UBER", "MARA", "NONE") and k not in disallowed_buy_symbols]
            for fallback_sym in ["OKLO", "SMR", "RDW", "PLTR", "SOFI"]:
                if fallback_sym not in target_pool and fallback_sym not in opt_puts and fallback_sym not in disallowed_buy_symbols:
                    target_pool.append(fallback_sym)

            seen_pool = set()
            for target_sym in target_pool:
                if target_sym in seen_pool or target_sym in ["IONQ", "UBER", "MARA"] or target_sym in opt_puts or target_sym in disallowed_buy_symbols:
                    continue
                seen_pool.add(target_sym)

                # Check OSINT Radar active risk veto before buying Kelly target
                try:
                    with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_osint:
                        conn_osint.execute("PRAGMA busy_timeout=30000;")
                        osint_row = conn_osint.execute("""
                            SELECT risk_veto, veto_reason FROM osint_radar_signals WHERE symbol = ? ORDER BY id DESC LIMIT 1
                        """, (target_sym,)).fetchone()
                    if osint_row and osint_row[0] == 1:
                        print(f"      [OSINT VETO] Kelly target {target_sym} blocked by OSINT intelligence: {osint_row[1]}")
                        continue
                except Exception:
                    pass

                q_res = bridge.call_tool("get_equity_quotes", {"symbols": [target_sym]})
                q_data = q_res.get("structuredContent", {}).get("data", {}) if q_res else {}
                target_px = 0.0
                quote_obj = None
                bid_p = 0.0
                ask_p = 0.0
                for r in q_data.get("results", []):
                    q = r.get("quote", {})
                    if q.get("symbol") == target_sym:
                        quote_obj = q
                        target_px = extract_current_price(q)
                        bid_p = float(q.get("bid_price") or 0.0)
                        ask_p = float(q.get("ask_price") or 0.0)

                if target_px > 0 and deployable_core_cash >= 5.00:
                    spendable = deployable_core_cash * 0.98
                    session = get_current_market_session()
                    if target_px <= spendable:
                        add_shares = int(spendable // target_px)
                    elif session == "regular_hours":
                        # Fractional share purchase strictly during regular exchange hours
                        add_shares = round(spendable / target_px, 6)
                    else:
                        print(f"      [*] Spendable cash (${spendable:.2f}) requires fractional purchase of {target_sym} at ${target_px:.2f}. Fractional routing held until regular market hours.")
                        add_shares = 0

                    if add_shares > 0:
                        # Spread guard check during off-hours
                        if session in ("extended_hours", "all_day_hours"):
                            if bid_p <= 0 or ask_p <= 0 or ask_p < bid_p or (ask_p - bid_p) > 0.05 + 1e-6:
                                print(f"      [SPREAD GUARD HOLD] Kelly candidate {target_sym} spread (${ask_p - bid_p:.2f}) > $0.05 in {session}. Held.")
                                continue

                        add_cost = round(add_shares * target_px, 2)
                        rationale = f"QTPO Kelly Compounding Recirculation: Adding {add_shares} shs of {target_sym} @ ${target_px:.2f} (Total: ${add_cost:.2f})"
                        print(f"\n>>> EXECUTING KELLY COMPOUNDING RECIRCULATION TRADE ({session}):")
                        print(f"    Symbol:      {target_sym}")
                        print(f"    Shares:      {add_shares}")
                        print(f"    Price:       ${target_px:.2f}")
                        print(f"    Total Cost:  ${add_cost:.2f}")
                        print(f"    Rationale:   {rationale}")

                        order = executor.execute_buy(target_sym, add_shares, target_px, rationale=rationale, quote=quote_obj)
                        trade_executed = order
                        logger.info("Kelly recirculation trade executed: %s, %s shares @ $%.2f", target_sym, str(add_shares), target_px)
                        break
    else:
        print(f"      Available cash (${cash:.2f}) fully deployed. Holdings fully invested.")

    # Final summary refresh
    updated_portfolio = monitor.get_portfolio_status()
    bridge.close()

    print(f"\n-------------------------------------------------------")
    print(f"  CYCLE COMPLETE")
    print(f"  Updated Total Value: ${updated_portfolio['total_value']:.2f}")
    print(f"  Updated Equity:      ${updated_portfolio['equity_value']:.2f}")
    print(f"  Remaining Cash:      ${updated_portfolio['cash']:.2f}")
    print(f"  Current Holdings:    {list(updated_portfolio['positions'].keys())}")
    print(f"=======================================================\n")

    return {
        "portfolio": updated_portfolio,
        "positions_closed": positions_closed,
        "trade_executed": trade_executed,
        "screened": screened[:5]
    }

if __name__ == "__main__":
    configure_logging()
    run_campaign_cycle()
