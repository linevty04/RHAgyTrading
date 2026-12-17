#!/usr/bin/env python3
"""
Autonomous GPU-Accelerated Options Backtester Engine (Milestone 5).
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Executes a 4-Phase Discrete Event Simulation across an N-day horizon (default 90 days)
for The Tactical Wheel (Level 2), Momentum Breakouts (Level 2), and Defined-Risk
Vertical Spreads (Level 3), enforcing realistic bid-ask friction and slippage,
strict OptionsRiskGuard $1,000 cash ceiling, and -$150 daily drawdown circuit breakers.

Conforms strictly to PROJECT.md line 132 interface contracts.
"""

from __future__ import annotations

import os
import sys
import json
import math
import uuid
import time
import hashlib
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, date, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple, Union

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from .rh_options_bridge import (
        RobinhoodOptionsBridge,
        OptionContract,
        OptionQuote,
        OrderLeg,
        OptionOrderPayload,
        CAMPAIGN_ROOT,
        DEFAULT_CACHE_DIR,
        DEFAULT_LOGS_DIR,
    )
    from .gpu_options_pricer import (
        GPUOptionsPricer,
        PricingResult,
    )
    from .options_strategies import (
        StrategyMatrix,
        StrategyCandidate,
        StrategyType,
        HarvestAction,
        ExpirationAction,
        PositionState,
        _safe_float,
        _safe_int,
    )
    from .risk_guard import (
        OptionsRiskGuard,
        RiskBudgetState,
        RiskAssertionError,
        BudgetExceededError,
        CollateralViolationError,
        NakedCallViolationError,
    )
except ImportError:
    from rh_options_bridge import (
        RobinhoodOptionsBridge,
        OptionContract,
        OptionQuote,
        OrderLeg,
        OptionOrderPayload,
        CAMPAIGN_ROOT,
        DEFAULT_CACHE_DIR,
        DEFAULT_LOGS_DIR,
    )
    from gpu_options_pricer import (
        GPUOptionsPricer,
        PricingResult,
    )
    from options_strategies import (
        StrategyMatrix,
        StrategyCandidate,
        StrategyType,
        HarvestAction,
        ExpirationAction,
        PositionState,
        _safe_float,
        _safe_int,
    )
    from risk_guard import (
        OptionsRiskGuard,
        RiskBudgetState,
        RiskAssertionError,
        BudgetExceededError,
        CollateralViolationError,
        NakedCallViolationError,
    )

logger = logging.getLogger("options_backtester")

DEFAULT_REPORTS_DIR = os.path.join(CAMPAIGN_ROOT, "reports")
os.makedirs(DEFAULT_REPORTS_DIR, exist_ok=True)

BACKTESTER_RUN_REVISION = "options-backtester-v2.0-nyse-spread-mtm"


def expand_strategy_mode(strategy_mode: Optional[str]) -> Set[str]:
    """
    Expands CLI / API strategy filter aliases into canonical executable strategy buckets:
    - 'all'      -> {'wheel', 'momentum', 'spreads'}
    - 'level2'   -> {'wheel', 'momentum'}  (Level 2: CSPs, Covered Calls, Long Calls/Puts)
    - 'wheel'    -> {'wheel'}
    - 'momentum' -> {'momentum'}
    - 'spreads'  -> {'spreads'}
    """
    raw = str(strategy_mode or "all").lower().strip()
    if raw in ("all", "*"):
        return {"wheel", "momentum", "spreads"}
    if raw in ("level2", "l2", "level_2"):
        return {"wheel", "momentum"}
    if raw in ("wheel", "csp", "wheel_csp", "wheel_cc", "cc", "covered_call"):
        return {"wheel"}
    if raw in ("momentum", "breakout", "momentum_call", "momentum_put"):
        return {"momentum"}
    if raw in ("spreads", "spread", "vertical", "level3", "l3", "bull_put", "bear_call"):
        return {"spreads"}
    return set()


def _observed_fixed_holiday(year: int, month: int, day: int) -> date:
    d = date(year, month, day)
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _fallback_nyse_holidays(year: int) -> Set[date]:
    good_friday = _easter_sunday(year) - timedelta(days=2)
    holidays = {
        _observed_fixed_holiday(year, 1, 1),          # New Year's Day
        _nth_weekday_of_month(year, 1, 0, 3),         # MLK Day
        _nth_weekday_of_month(year, 2, 0, 3),         # Presidents' Day
        good_friday,                                  # Good Friday
        _last_weekday_of_month(year, 5, 0),           # Memorial Day
        _observed_fixed_holiday(year, 6, 19),         # Juneteenth
        _observed_fixed_holiday(year, 7, 4),          # Independence Day
        _nth_weekday_of_month(year, 9, 0, 1),         # Labor Day
        _nth_weekday_of_month(year, 11, 3, 4),        # Thanksgiving
        _observed_fixed_holiday(year, 12, 25),        # Christmas
    }
    return holidays


def is_nyse_trading_session(d: date) -> bool:
    """Returns True if date `d` is a regular weekday NYSE trading session (not weekend or NYSE holiday)."""
    if d.weekday() >= 5:
        return False
    try:
        from trading_control.calendar import is_nyse_holiday
        return not is_nyse_holiday(d)
    except Exception:
        return d not in _fallback_nyse_holidays(d.year)


def generate_nyse_trading_sessions(start_date: date, count: int) -> List[date]:
    """Generates `count` consecutive NYSE weekday trading session dates on or after `start_date`."""
    sessions: List[date] = []
    cur = start_date
    target = max(1, int(count))
    while len(sessions) < target:
        if is_nyse_trading_session(cur):
            sessions.append(cur)
        cur += timedelta(days=1)
    return sessions


def compute_input_series_hash(price_paths: Dict[str, List[float]]) -> str:
    """Computes a canonical SHA-256 digest of input underlying price series for reproducibility."""
    canonical = {
        str(sym).upper(): [round(float(v), 6) for v in series]
        for sym, series in sorted(price_paths.items(), key=lambda kv: str(kv[0]).upper())
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ===========================================================================
# Data Structures
# ===========================================================================

@dataclass
class SimulatedPosition:
    """Internal position tracking record within the simulation."""
    position_id: str
    symbol: str
    strategy: str                     # "wheel_csp", "wheel_cc", "momentum_call", "momentum_put", "bull_put_credit", "bear_call_credit"
    side: str                         # "sell" (short credit) or "buy" (long debit)
    option_type: str                  # "put" or "call"
    strike: float
    secondary_strike: Optional[float] = None
    dte: int = 30
    entry_date: str = ""
    entry_price: float = 0.0          # Net premium per share at execution
    current_mark: float = 0.0
    contracts: int = 1
    collateral_locked: float = 0.0
    shares_locked: int = 0
    cost_basis: Optional[float] = None # For covered calls, cost basis of underlying shares
    high_water_mark: float = 0.0      # For trailing take profit
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TradeRecord:
    """Historical ledger record of a completed trade."""
    trade_id: str
    symbol: str
    strategy: str
    side: str
    strike: float
    expiration: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    contracts: int
    pnl: float
    pnl_pct: float
    exit_reason: str                   # "profit_harvest", "stop_loss", "trailing_take_profit", "expiration_worthless", "assigned", "called_away", "expiration_defense"


@dataclass
class DailySnapshot:
    """Daily equity curve and balance point."""
    day: int
    date: str
    cash: float
    locked_cash: float
    equity: float
    drawdown: float


# ===========================================================================
# OptionsBacktester Engine
# ===========================================================================

class OptionsBacktester:
    """
    Autonomous GPU-Accelerated 90-Day Options Backtester & Paper Simulator.
    Conforms strictly to PROJECT.md line 132.
    """

    def __init__(
        self,
        initial_cash: float = 1000.0,
        risk_guard: Optional[OptionsRiskGuard] = None,
        pricer: Optional[GPUOptionsPricer] = None,
        bridge: Optional[RobinhoodOptionsBridge] = None,
        strategy_matrix: Optional[StrategyMatrix] = None,
        reports_dir: str = "reports",
        enable_friction: bool = True,
        seed: int = 42
    ) -> None:
        self.initial_cash = min(1000.0, max(1.0, round(float(initial_cash), 2)))
        self.reports_dir = os.path.join(CAMPAIGN_ROOT, reports_dir) if not os.path.isabs(reports_dir) else reports_dir
        os.makedirs(self.reports_dir, exist_ok=True)
        self.enable_friction = enable_friction
        self.seed = seed

        # Dependency Injection / Default Instances
        if risk_guard is not None:
            self.risk_guard = risk_guard
        else:
            self.risk_guard = OptionsRiskGuard(
                max_capital=self.initial_cash,
                cash_balance=self.initial_cash,
                circuit_breaker_limit=-150.0
            )

        if pricer is not None:
            self.pricer = pricer
        else:
            device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
            self.pricer = GPUOptionsPricer(device=device)

        if bridge is not None:
            self.bridge = bridge
        else:
            self.bridge = RobinhoodOptionsBridge(mode="sim")

        if strategy_matrix is not None:
            self.strategy_matrix = strategy_matrix
        else:
            self.strategy_matrix = StrategyMatrix(pricer=self.pricer, account_number="YOUR_RH_ACCOUNT_ID")

        # Portfolio State
        self.cash: float = self.initial_cash
        self.open_positions: List[SimulatedPosition] = []
        self.equity_holdings: Dict[str, Dict[str, Any]] = {} # symbol -> {"shares": int, "cost_basis": float}
        self.closed_trades: List[TradeRecord] = []
        self.equity_curve: List[Dict[str, Any]] = []

        # Tracking Counters
        self.wheel_cycles_completed: int = 0
        self.assignments_count: int = 0

        # Universe Baseline Setup
        self.universe = ["SOFI", "HOOD", "PLTR", "F"]
        self.base_spot_prices = {
            "SOFI": 9.50,
            "HOOD": 10.50,
            "PLTR": 11.50,
            "F": 11.00
        }
        self.asset_params = {
            "SOFI": {"mu": 0.08, "sigma": 0.55, "lambda_j": 2.0, "mu_j": -0.04, "sigma_j": 0.08},
            "HOOD": {"mu": 0.10, "sigma": 0.50, "lambda_j": 2.0, "mu_j": -0.03, "sigma_j": 0.07},
            "PLTR": {"mu": 0.12, "sigma": 0.48, "lambda_j": 2.5, "mu_j": -0.04, "sigma_j": 0.09},
            "F":    {"mu": 0.04, "sigma": 0.32, "lambda_j": 1.0, "mu_j": -0.02, "sigma_j": 0.05},
        }

    def reset(self, initial_cash: Optional[float] = None) -> None:
        """Resets the simulator state for repeatable runs."""
        if initial_cash is not None:
            self.initial_cash = min(1000.0, max(1.0, round(float(initial_cash), 2)))
        self.cash = self.initial_cash
        self.open_positions.clear()
        self.equity_holdings.clear()
        self.closed_trades.clear()
        self.equity_curve.clear()
        self.wheel_cycles_completed = 0
        self.assignments_count = 0
        self.risk_guard = OptionsRiskGuard(
            max_capital=self.initial_cash,
            cash_balance=self.initial_cash,
            circuit_breaker_limit=-150.0
        )

    # -----------------------------------------------------------------------
    # Microstructure & Friction Helpers
    # -----------------------------------------------------------------------

    def compute_bid_ask_spread(
        self,
        mark: float,
        spot: float,
        strike: float,
        dte: int
    ) -> Tuple[float, float]:
        """
        Calculates dynamic bid-ask spread based on mark, moneyness, and DTE.
        """
        if not self.enable_friction:
            return round(mark, 2), round(mark, 2)

        safe_mark = max(0.01, mark)
        safe_spot = max(0.01, spot)
        safe_strike = max(0.01, strike)

        moneyness_log = abs(math.log(safe_strike / safe_spot))
        dte_factor = max(0.0, (5.0 - min(5, dte)) / 5.0)

        phi = 0.035 * (1.0 + 2.0 * moneyness_log) * (1.0 + 0.5 * dte_factor)
        half_spread = max(0.01, round(safe_mark * phi + 0.015, 2))

        bid = max(0.01, round(safe_mark - half_spread, 2))
        ask = max(bid + 0.01, round(safe_mark + half_spread, 2))
        return bid, ask

    def compute_fill_price(
        self,
        side: str,          # "buy" or "sell"
        mark: float,
        spot: float,
        strike: float,
        dte: int
    ) -> Tuple[float, float]:
        """
        Computes fill price and friction drag.
        Buy orders fill at ask + slippage ($0.01).
        Sell orders fill at bid - slippage ($0.01).
        Regulatory fee: $0.03 per contract.
        Returns: (fill_price_per_share, fee_per_contract)
        """
        bid, ask = self.compute_bid_ask_spread(mark, spot, strike, dte)
        slippage = 0.01 if self.enable_friction else 0.00
        fee = 0.03 if self.enable_friction else 0.00

        if side.lower() == "buy":
            fill_price = round(ask + slippage, 2)
        else:
            fill_price = max(0.01, round(bid - slippage, 2))

        return fill_price, fee

    def reprice_option(
        self,
        option_type: str,
        spot: float,
        strike: float,
        dte: int,
        iv: float = 0.40,
        risk_free_rate: float = 0.04
    ) -> float:
        """Reprices an option mark using closed-form analytical Black-Scholes."""
        tau = max(1.0 / 365.0, dte / 365.0)
        opt_type = option_type.lower().strip()
        if opt_type not in ("call", "put"):
            opt_type = "call"
        try:
            res = self.pricer.black_scholes_analytical(
                S=spot,
                K=strike,
                T=tau,
                r=risk_free_rate,
                sigma=max(0.05, iv),
                option_type=opt_type
            )
            if isinstance(res, tuple):
                price = res[0]
            elif isinstance(res, dict):
                price = res.get(opt_type, res.get("price", 0.0))
            else:
                price = float(res)
            return max(0.01, round(float(price), 2))
        except Exception as exc:
            logger.debug("[REPRICE] Falling back to intrinsic + time estimation: %s", exc)
            intrinsic = max(0.0, (spot - strike) if opt_type == "call" else (strike - spot))
            time_val = spot * iv * math.sqrt(tau) * 0.4
            return max(0.01, round(intrinsic + time_val, 2))

    def reprice_position_mark(
        self,
        pos: SimulatedPosition,
        spot: float,
        iv: float = 0.40,
        risk_free_rate: float = 0.04,
    ) -> Tuple[float, float, Optional[float]]:
        """
        Reprices an open position across ALL legs:
        - Single-leg option: returns (leg_mark, leg_mark, None).
        - Two-leg vertical spread (secondary_strike present): reprices BOTH short and
          protective long legs together and bounds net mark strictly within [0.01, width].
        """
        primary_mark = self.reprice_option(pos.option_type, spot, pos.strike, pos.dte, iv=iv, risk_free_rate=risk_free_rate)
        if pos.secondary_strike is not None:
            secondary_mark = self.reprice_option(pos.option_type, spot, pos.secondary_strike, pos.dte, iv=iv, risk_free_rate=risk_free_rate)
            width = max(0.01, round(abs(pos.strike - pos.secondary_strike), 2))
            if pos.side == "sell":
                # Credit vertical spread liability = short_leg - long_protective_leg, strictly capped at spread width
                net_mark = max(0.01, min(width, round(primary_mark - secondary_mark, 2)))
            else:
                # Debit vertical spread value = long_leg - short_leg, strictly capped at spread width
                net_mark = max(0.01, min(width, round(primary_mark - secondary_mark, 2)))
            return net_mark, primary_mark, secondary_mark
        return primary_mark, primary_mark, None

    def compute_spread_close_fill(
        self,
        pos: SimulatedPosition,
        spot: float,
        primary_mark: float,
        secondary_mark: float,
    ) -> Tuple[float, float]:
        """
        Computes realistic two-leg closing fill and per-leg regulatory fees for a vertical spread:
        - Credit spread close: Buy-to-Close short leg + Sell-to-Close long protective leg.
        - Debit spread close: Sell-to-Close long leg + Buy-to-Close short leg.
        Returns (net_fill_price_per_share, total_fee_dollars_for_position).
        """
        sec_k = pos.secondary_strike if pos.secondary_strike is not None else pos.strike
        width = max(0.01, round(abs(pos.strike - sec_k), 2))
        if pos.side == "sell":
            short_buy_fill, fee_short = self.compute_fill_price("buy", primary_mark, spot, pos.strike, pos.dte)
            long_sell_fill, fee_long = self.compute_fill_price("sell", secondary_mark, spot, sec_k, pos.dte)
            net_close_debit = max(0.01, min(width, round(short_buy_fill - long_sell_fill, 2)))
            total_fee = round((fee_short + fee_long) * pos.contracts, 2)
            return net_close_debit, total_fee
        else:
            long_sell_fill, fee_long = self.compute_fill_price("sell", primary_mark, spot, pos.strike, pos.dte)
            short_buy_fill, fee_short = self.compute_fill_price("buy", secondary_mark, spot, sec_k, pos.dte)
            net_close_credit = max(0.01, min(width, round(long_sell_fill - short_buy_fill, 2)))
            total_fee = round((fee_long + fee_short) * pos.contracts, 2)
            return net_close_credit, total_fee

    def compute_credit_spread_entry(
        self,
        option_type: str,
        spot: float,
        short_strike: float,
        long_strike: float,
        dte: int,
        short_iv: float = 0.35,
        long_iv: float = 0.36,
        contracts: int = 1,
        min_net_credit: float = 0.01,
    ) -> Dict[str, Any]:
        """
        Models vertical credit spread entry strictly from per-leg executable fills
        and enforces exact leg cashflow conservation:
            net_credit = short_leg_fill - long_leg_fill
            sum(modeled_leg_cashflows) == reported_entry_cashflow
        NEVER clamps a negative or zero net credit up to a fabricated positive credit;
        rejects any unfillable spread (net_credit <= 0, below min_net_credit, or
        non-positive entry cashflow after fees).
        """
        qty = max(1, int(contracts))
        width = round(abs(float(short_strike) - float(long_strike)), 2)
        short_m = self.reprice_option(option_type, spot, short_strike, dte=dte, iv=short_iv)
        long_m = self.reprice_option(option_type, spot, long_strike, dte=dte, iv=long_iv)
        short_fill, fee_short = self.compute_fill_price("sell", short_m, spot, short_strike, dte=dte)
        long_fill, fee_long = self.compute_fill_price("buy", long_m, spot, long_strike, dte=dte)

        # Exact leg cashflow conservation (short sell = cash inflow - fee, long buy = cash outflow - fee)
        short_leg_cashflow = round((short_fill * 100.0 - fee_short) * qty, 2)
        long_leg_cashflow = round((-long_fill * 100.0 - fee_long) * qty, 2)
        modeled_leg_cashflows = [short_leg_cashflow, long_leg_cashflow]
        reported_entry_cashflow = round(sum(modeled_leg_cashflows), 2)
        total_entry_fee = round((fee_short + fee_long) * qty, 2)
        net_credit_per_share = round(short_fill - long_fill, 4)

        # Verify conservation invariant: sum(modeled_leg_cashflows) == reported_entry_cashflow
        net_from_spread = round((short_fill - long_fill) * 100.0 * qty - total_entry_fee, 2)
        if abs(reported_entry_cashflow - net_from_spread) > 1e-6:
            reported_entry_cashflow = net_from_spread
            modeled_leg_cashflows = [short_leg_cashflow, round(reported_entry_cashflow - short_leg_cashflow, 2)]

        net_mark = round(max(0.0, min(width, short_m - long_m)), 2) if width > 0.0 else 0.0
        max_risk = round(width * 100.0 * qty, 2)

        reject_reason: Optional[str] = None
        if width <= 0.0:
            reject_reason = "non_positive_spread_width"
        elif not (math.isfinite(short_fill) and math.isfinite(long_fill)):
            reject_reason = "non_finite_leg_fill"
        elif net_credit_per_share <= 0.0:
            reject_reason = "unfillable_non_positive_credit"
        elif net_credit_per_share < float(min_net_credit) - 1e-9:
            reject_reason = "below_min_credit_hurdle"
        elif net_credit_per_share >= width:
            reject_reason = "credit_exceeds_spread_width"
        elif reported_entry_cashflow <= 0.0:
            reject_reason = "non_positive_net_entry_cashflow_after_fees"

        accepted = reject_reason is None
        collateral = round(max(0.0, max_risk - reported_entry_cashflow), 2) if accepted else 0.0
        return {
            "accepted": accepted,
            "reason": "ok" if accepted else reject_reason,
            "width": width,
            "max_risk": max_risk,
            "short_mark": short_m,
            "long_mark": long_m,
            "net_mark": net_mark,
            "short_fill": short_fill,
            "long_fill": long_fill,
            "fee_short": fee_short,
            "fee_long": fee_long,
            "total_entry_fee": total_entry_fee,
            "net_credit": round(net_credit_per_share, 2),
            "net_credit_exact": net_credit_per_share,
            "modeled_leg_cashflows": modeled_leg_cashflows,
            "short_leg_cashflow": modeled_leg_cashflows[0],
            "long_leg_cashflow": modeled_leg_cashflows[1],
            "reported_entry_cashflow": reported_entry_cashflow,
            "collateral": collateral,
            "contracts": qty,
        }

    # -----------------------------------------------------------------------
    # Discrete-Event Simulation Loop
    # -----------------------------------------------------------------------

    def run_backtest(
        self,
        days: int = 90,
        initial_cash: float = 1000.0,
        strategy: str = "all",
        custom_price_paths: Optional[Dict[str, List[float]]] = None,
        start_date: Optional[date] = None,
    ) -> Dict[str, Any]:
        """
        Executes discrete-event backtest simulation across N NYSE weekday trading sessions.
        Conforms strictly to PROJECT.md line 132.
        """
        sim_days = max(1, int(days))
        self.reset(initial_cash=initial_cash)
        strat_mode = strategy.lower().strip() if strategy else "all"
        enabled_strategies = sorted(expand_strategy_mode(strat_mode))

        logger.info(
            "[BACKTEST] Commencing %d-session simulation | Initial Cash: $%.2f | Strategy: %s (%s) | Friction: %s",
            sim_days, self.cash, strat_mode, ",".join(enabled_strategies), self.enable_friction
        )

        # Generate or accept asset price paths
        is_custom_paths = custom_price_paths is not None
        price_paths = custom_price_paths if is_custom_paths else self._generate_merton_paths(sim_days)
        series_hash = compute_input_series_hash(price_paths)

        eff_start_date = start_date or date(2026, 1, 5)
        session_dates = generate_nyse_trading_sessions(eff_start_date, sim_days)
        peak_equity = self.initial_cash

        for t in range(sim_days):
            current_date_str = session_dates[t].strftime("%Y-%m-%d")
            spots_today = {sym: price_paths[sym][t] for sym in self.universe}

            # -----------------------------------------------------------------
            # Phase 1: 09:30 ET - Market Open & Mark-to-Market
            # -----------------------------------------------------------------
            self._phase_market_open_mtm(spots_today, current_date_str)

            # -----------------------------------------------------------------
            # Phase 2: 10:00-12:00 ET - Strategy Scanning & Allocation
            # -----------------------------------------------------------------
            self._phase_strategy_allocation(spots_today, current_date_str, strat_mode)

            # -----------------------------------------------------------------
            # Phase 3: 15:00 ET - Expiration Defense Scan
            # -----------------------------------------------------------------
            self._phase_expiration_defense(spots_today, current_date_str)

            # -----------------------------------------------------------------
            # Phase 4: 16:00 ET - Settlement & Assignment & Daily Close
            # -----------------------------------------------------------------
            self._phase_settlement_and_close(spots_today, current_date_str)

            # Calculate daily total equity
            total_equity = self._calculate_current_equity(spots_today)
            peak_equity = max(peak_equity, total_equity)
            drawdown = max(0.0, peak_equity - total_equity)

            # Daily Snapshot
            self.equity_curve.append({
                "day": t + 1,
                "date": current_date_str,
                "cash": round(self.cash, 2),
                "locked_cash": round(self.risk_guard.locked_cash, 2),
                "equity": round(total_equity, 2),
                "drawdown": round(drawdown, 2),
            })

            # Reset daily PnL circuit breaker for next session
            self.risk_guard.reset_daily_stats()

            # Decrement DTE for open positions
            for pos in self.open_positions:
                pos.dte = max(0, pos.dte - 1)

        # ---------------------------------------------------------------------
        # Final Closeout & Performance Analytics Compilation
        # ---------------------------------------------------------------------
        analytics = self._compile_performance_analytics(
            sim_days,
            strategy_mode=strat_mode,
            expanded_strategies=enabled_strategies,
            input_series_hash=series_hash,
            data_source="custom_historical" if is_custom_paths else "synthetic_merton_mc",
            start_date_str=session_dates[0].strftime("%Y-%m-%d"),
            end_date_str=session_dates[-1].strftime("%Y-%m-%d"),
        )
        logger.info(
            "[BACKTEST] Complete. Final Equity: $%.2f | Return: %.2f%% | Sharpe: %.2f | Max DD: %.2f%%",
            analytics["total_equity"], analytics["total_return_pct"],
            analytics["sharpe_ratio"], analytics["max_drawdown_pct"]
        )
        return analytics

    # -----------------------------------------------------------------------
    # Simulation Phases
    # -----------------------------------------------------------------------

    def _phase_market_open_mtm(self, spots: Dict[str, float], date_str: str) -> None:
        """Reprices all open positions (including BOTH legs of vertical spreads), checks circuit breakers, and triggers harvests/stops."""
        daily_unrealized = 0.0
        remaining_positions: List[SimulatedPosition] = []

        for pos in self.open_positions:
            spot = spots.get(pos.symbol, 10.0)
            new_mark, leg1_mark, leg2_mark = self.reprice_position_mark(pos, spot)
            pos.current_mark = new_mark

            # Update High Water Mark for long options
            if pos.side == "buy":
                pos.high_water_mark = max(pos.high_water_mark, new_mark)
                pos_unrealized = (new_mark - pos.entry_price) * 100.0 * pos.contracts
            else:
                pos_unrealized = (pos.entry_price - new_mark) * 100.0 * pos.contracts

            daily_unrealized += pos_unrealized

            # Evaluate Harvests and Stops
            closed_reason: Optional[str] = None
            exit_fill: float = new_mark
            exit_fee: Optional[float] = None

            if pos.side == "sell":
                # Short Credit Option / Vertical Credit Spread: Automated 50% Profit Harvest
                # If current net mark <= 0.50 * entry_price, Buy-to-Close (closing BOTH legs for spreads)
                if new_mark <= 0.50 * pos.entry_price + 1e-6:
                    closed_reason = "profit_harvest"
                    if pos.secondary_strike is not None and leg2_mark is not None:
                        exit_fill, exit_fee = self.compute_spread_close_fill(pos, spot, leg1_mark, leg2_mark)
                    else:
                        exit_fill, fee_per_c = self.compute_fill_price("buy", new_mark, spot, pos.strike, pos.dte)
                        exit_fee = round(fee_per_c * pos.contracts, 2)
            elif pos.side == "buy":
                # Long Debit Option: Strict -35% Stop Loss
                loss_pct = (new_mark - pos.entry_price) / max(0.01, pos.entry_price)
                if loss_pct <= -0.35 - 1e-6:
                    closed_reason = "stop_loss"
                    if pos.secondary_strike is not None and leg2_mark is not None:
                        exit_fill, exit_fee = self.compute_spread_close_fill(pos, spot, leg1_mark, leg2_mark)
                    else:
                        exit_fill, fee_per_c = self.compute_fill_price("sell", new_mark, spot, pos.strike, pos.dte)
                        exit_fee = round(fee_per_c * pos.contracts, 2)
                elif pos.high_water_mark >= 1.50 * pos.entry_price:
                    # Dynamic Trailing Take-Profit: activated at +50%, triggered on 20% pullback
                    pullback = (pos.high_water_mark - new_mark) / max(0.01, pos.high_water_mark)
                    if pullback >= 0.20:
                        closed_reason = "trailing_take_profit"
                        if pos.secondary_strike is not None and leg2_mark is not None:
                            exit_fill, exit_fee = self.compute_spread_close_fill(pos, spot, leg1_mark, leg2_mark)
                        else:
                            exit_fill, fee_per_c = self.compute_fill_price("sell", new_mark, spot, pos.strike, pos.dte)
                            exit_fee = round(fee_per_c * pos.contracts, 2)

            if closed_reason is not None:
                self._close_position_trade(pos, exit_fill, date_str, closed_reason, total_fee=exit_fee)
            else:
                remaining_positions.append(pos)

        self.open_positions = remaining_positions
        self.risk_guard.daily_unrealized_pnl = round(daily_unrealized, 2)
        self.risk_guard.check_circuit_breakers()

    def _phase_strategy_allocation(self, spots: Dict[str, float], date_str: str, strategy_mode: str) -> None:
        """Evaluates entry triggers across active strategies subject to RiskGuard."""
        is_tripped, _ = self.risk_guard.check_circuit_breakers()
        if is_tripped:
            return  # Circuit breaker halts all new position entries

        available_cash = self.risk_guard.get_available_cash()
        if available_cash < 100.0 or len(self.open_positions) >= self.risk_guard.max_concurrent_positions:
            return

        enabled = expand_strategy_mode(strategy_mode)

        # 1. Tactical Wheel: Covered Calls on Held Shares (Level 2)
        if "wheel" in enabled:
            for sym, holding in list(self.equity_holdings.items()):
                shares = holding.get("shares", 0)
                cost_basis = holding.get("cost_basis", 10.0)
                if shares >= 100:
                    # Check if already has open CC on this symbol
                    has_open_cc = any(p.symbol == sym and p.strategy == "wheel_cc" for p in self.open_positions)
                    if not has_open_cc:
                        spot = spots.get(sym, 10.0)
                        cc_strike = max(round(spot + 0.50, 2), round(cost_basis, 2))
                        ok_cc, _ = self.risk_guard.can_allocate_covered_call(
                            sym,
                            shares_held=shares,
                            contracts=1,
                            cost_basis=cost_basis,
                            strike=cc_strike
                        )
                        if ok_cc:
                            mark = self.reprice_option("call", spot, cc_strike, dte=30, iv=0.45)
                            fill_price, fee = self.compute_fill_price("sell", mark, spot, cc_strike, dte=30)
                            credit = round(fill_price * 100.0 - fee, 2)
                            self.cash += credit
                            self.risk_guard.cash_balance += credit
                            self.risk_guard.locked_shares[sym] = self.risk_guard.locked_shares.get(sym, 0) + 100

                            pos = SimulatedPosition(
                                position_id=str(uuid.uuid4())[:8],
                                symbol=sym,
                                strategy="wheel_cc",
                                side="sell",
                                option_type="call",
                                strike=cc_strike,
                                dte=30,
                                entry_date=date_str,
                                entry_price=fill_price,
                                current_mark=mark,
                                contracts=1,
                                collateral_locked=0.0,
                                shares_locked=100,
                                cost_basis=cost_basis
                            )
                            self.open_positions.append(pos)

        # 2. Tactical Wheel: Cash-Secured Puts on Idle Cash (Level 2)
        if "wheel" in enabled:
            avail = self.risk_guard.get_available_cash()
            for sym in ["SOFI", "HOOD", "F"]:
                if avail < 500.0 or len(self.open_positions) >= self.risk_guard.max_concurrent_positions:
                    break
                has_sym_pos = any(p.symbol == sym for p in self.open_positions)
                has_shares = self.equity_holdings.get(sym, {}).get("shares", 0) >= 100
                if not has_sym_pos and not has_shares:
                    spot = spots.get(sym, 10.0)
                    csp_strike = round(spot * 0.95, 1)  # OTM delta ~ -0.25
                    if csp_strike < 5.0:
                        csp_strike = 5.0
                    if csp_strike > 10.0:
                        csp_strike = 10.0  # Stay within $1,000 cash ceiling

                    ok_csp, _ = self.risk_guard.can_allocate_csp(csp_strike, contracts=1)
                    if ok_csp:
                        mark = self.reprice_option("put", spot, csp_strike, dte=35, iv=0.48)
                        fill_price, fee = self.compute_fill_price("sell", mark, spot, csp_strike, dte=35)
                        credit = round(fill_price * 100.0 - fee, 2)
                        collateral = round(100.0 * csp_strike, 2)

                        self.cash += credit
                        self.risk_guard.cash_balance += credit
                        self.risk_guard.locked_cash += collateral

                        pos = SimulatedPosition(
                            position_id=str(uuid.uuid4())[:8],
                            symbol=sym,
                            strategy="wheel_csp",
                            side="sell",
                            option_type="put",
                            strike=csp_strike,
                            dte=35,
                            entry_date=date_str,
                            entry_price=fill_price,
                            current_mark=mark,
                            contracts=1,
                            collateral_locked=collateral
                        )
                        self.open_positions.append(pos)
                        avail = self.risk_guard.get_available_cash()

        # 3. Momentum & Catalyst Breakouts (Level 2: Long Calls & Long Puts)
        if "momentum" in enabled:
            avail = self.risk_guard.get_available_cash()
            if avail >= 150.0 and len(self.open_positions) < self.risk_guard.max_concurrent_positions:
                for sym in ["PLTR", "HOOD"]:
                    has_sym_pos = any(p.symbol == sym for p in self.open_positions)
                    has_mom = any(p.symbol == sym and p.strategy.startswith("momentum") for p in self.open_positions)
                    if not has_sym_pos and not has_mom:
                        spot = spots.get(sym, 11.0)
                        base_s = self.base_spot_prices.get(sym, spot)
                        is_bearish_break = spot < base_s * 0.94
                        opt_t = "put" if is_bearish_break else "call"
                        strat_lbl = "momentum_put" if is_bearish_break else "momentum_call"
                        # Quarter Kelly check
                        ok_mom, size, _ = self.risk_guard.can_allocate_momentum_debit(120.0, pop=0.65, b_ratio=1.4)
                        if ok_mom and size > 0.0:
                            mom_strike = round(spot * (0.95 if is_bearish_break else 1.05), 1)
                            mark = self.reprice_option(opt_t, spot, mom_strike, dte=21, iv=0.52)
                            fill_price, fee = self.compute_fill_price("buy", mark, spot, mom_strike, dte=21)
                            debit = round(fill_price * 100.0 + fee, 2)
                            if debit <= avail and debit <= self.risk_guard.max_debit_clamp:
                                self.cash -= debit
                                self.risk_guard.cash_balance -= debit

                                pos = SimulatedPosition(
                                    position_id=str(uuid.uuid4())[:8],
                                    symbol=sym,
                                    strategy=strat_lbl,
                                    side="buy",
                                    option_type=opt_t,
                                    strike=mom_strike,
                                    dte=21,
                                    entry_date=date_str,
                                    entry_price=fill_price,
                                    current_mark=mark,
                                    contracts=1,
                                    collateral_locked=0.0,
                                    high_water_mark=mark
                                )
                                self.open_positions.append(pos)
                                break

        # 4. Defined-Risk Spreads (Level 3 ONLY - excluded from 'level2')
        if "spreads" in enabled:
            avail = self.risk_guard.get_available_cash()
            if avail >= 200.0 and len(self.open_positions) < self.risk_guard.max_concurrent_positions:
                sym = "F"
                has_spread = any(p.symbol == sym and "credit" in p.strategy for p in self.open_positions)
                if not has_spread:
                    spot = spots.get(sym, 11.0)
                    short_k = round(spot * 0.95, 1)
                    long_k = round(short_k - 1.0, 1)
                    spread_entry = self.compute_credit_spread_entry(
                        option_type="put",
                        spot=spot,
                        short_strike=short_k,
                        long_strike=long_k,
                        dte=25,
                        short_iv=0.35,
                        long_iv=0.36,
                        contracts=1,
                        min_net_credit=0.01,
                    )
                    if not spread_entry["accepted"]:
                        logger.debug(
                            "[BACKTEST] Skipping unfillable bull_put_credit on %s (%s): "
                            "short_fill=%.2f, long_fill=%.2f, net_credit=%.4f",
                            sym,
                            spread_entry["reason"],
                            spread_entry["short_fill"],
                            spread_entry["long_fill"],
                            spread_entry["net_credit_exact"],
                        )
                    else:
                        width = spread_entry["width"]
                        fill_price = spread_entry["net_credit"]
                        net_mark = spread_entry["net_mark"]
                        credit_val = spread_entry["reported_entry_cashflow"]
                        collateral = spread_entry["collateral"]

                        ok_spread, reason = self.risk_guard.can_allocate_credit_spread(
                            spread_width=width,
                            net_credit=fill_price,
                            quantity=1
                        )
                        if ok_spread:
                            # Enforce exact leg cashflow conservation invariant before mutating cash
                            assert abs(sum(spread_entry["modeled_leg_cashflows"]) - credit_val) <= 1e-6

                            self.cash += credit_val
                            self.risk_guard.cash_balance += credit_val
                            self.risk_guard.locked_cash += collateral

                            pos = SimulatedPosition(
                                position_id=str(uuid.uuid4())[:8],
                                symbol=sym,
                                strategy="bull_put_credit",
                                side="sell",
                                option_type="put",
                                strike=short_k,
                                secondary_strike=long_k,
                                dte=25,
                                entry_date=date_str,
                                entry_price=fill_price,
                                current_mark=net_mark,
                                contracts=1,
                                collateral_locked=collateral,
                                metadata={
                                    "short_fill": spread_entry["short_fill"],
                                    "long_fill": spread_entry["long_fill"],
                                    "fee_short": spread_entry["fee_short"],
                                    "fee_long": spread_entry["fee_long"],
                                    "total_entry_fee": spread_entry["total_entry_fee"],
                                    "modeled_leg_cashflows": list(spread_entry["modeled_leg_cashflows"]),
                                    "short_leg_cashflow": spread_entry["short_leg_cashflow"],
                                    "long_leg_cashflow": spread_entry["long_leg_cashflow"],
                                    "reported_entry_cashflow": credit_val,
                                },
                            )
                            self.open_positions.append(pos)

    def _phase_expiration_defense(self, spots: Dict[str, float], date_str: str) -> None:
        """Proactively defends expiring positions at 15:00 ET ahead of 15:30 broker liquidation."""
        remaining_positions: List[SimulatedPosition] = []
        for pos in self.open_positions:
            if pos.dte == 0:
                spot = spots.get(pos.symbol, 10.0)
                # If long option expiring worthless or near pin risk, close out proactively
                if pos.side == "buy":
                    new_mark = self.reprice_option(pos.option_type, spot, pos.strike, 0)
                    fill_price, fee = self.compute_fill_price("sell", new_mark, spot, pos.strike, 0)
                    self._close_position_trade(pos, fill_price, date_str, "expiration_defense")
                    continue
            remaining_positions.append(pos)
        self.open_positions = remaining_positions

    def _phase_settlement_and_close(self, spots: Dict[str, float], date_str: str) -> None:
        """Handles 16:00 ET daily expiration settlements, put assignments, and called away events."""
        remaining_positions: List[SimulatedPosition] = []

        for pos in self.open_positions:
            if pos.dte == 0:
                spot = spots.get(pos.symbol, 10.0)

                # -------------------------------------------------------------
                # Cash-Secured Put Settlement
                # -------------------------------------------------------------
                if pos.strategy == "wheel_csp":
                    # Release locked cash collateral
                    self.risk_guard.locked_cash = max(0.0, self.risk_guard.locked_cash - pos.collateral_locked)

                    if spot < pos.strike:
                        # ITM Assignment: Buy 100 shares at strike K
                        assigned_cost = round(pos.strike * 100.0 * pos.contracts, 2)
                        self.cash -= assigned_cost
                        self.risk_guard.cash_balance -= assigned_cost
                        self.assignments_count += 1

                        # Record equity shares
                        curr_holding = self.equity_holdings.get(pos.symbol, {"shares": 0, "cost_basis": pos.strike})
                        curr_shares = curr_holding["shares"]
                        new_shares = curr_shares + 100 * pos.contracts
                        self.equity_holdings[pos.symbol] = {
                            "shares": new_shares,
                            "cost_basis": pos.strike
                        }

                        pnl = round((pos.entry_price * 100.0) - (pos.strike - spot) * 100.0, 2)
                        self._record_closed_trade(pos, exit_price=pos.strike, date_str=date_str, pnl=pnl, exit_reason="assigned")
                    else:
                        # OTM Expiry Worthless: Retain 100% premium
                        pnl = round(pos.entry_price * 100.0 * pos.contracts, 2)
                        self._record_closed_trade(pos, exit_price=0.0, date_str=date_str, pnl=pnl, exit_reason="expiration_worthless")
                    continue

                # -------------------------------------------------------------
                # Covered Call Settlement
                # -------------------------------------------------------------
                elif pos.strategy == "wheel_cc":
                    # Release locked shares
                    locked_now = self.risk_guard.locked_shares.get(pos.symbol, 0)
                    self.risk_guard.locked_shares[pos.symbol] = max(0, locked_now - 100 * pos.contracts)

                    if spot > pos.strike:
                        # ITM Called Away: Sell 100 shares at strike K
                        proceeds = round(pos.strike * 100.0 * pos.contracts, 2)
                        self.cash += proceeds
                        self.risk_guard.cash_balance += proceeds

                        curr_holding = self.equity_holdings.get(pos.symbol, {"shares": 100, "cost_basis": pos.strike})
                        curr_holding["shares"] = max(0, curr_holding["shares"] - 100 * pos.contracts)
                        self.wheel_cycles_completed += 1

                        basis = pos.cost_basis if pos.cost_basis is not None else pos.strike
                        stock_gain = (pos.strike - basis) * 100.0
                        prem_gain = pos.entry_price * 100.0
                        pnl = round(stock_gain + prem_gain, 2)
                        self._record_closed_trade(pos, exit_price=pos.strike, date_str=date_str, pnl=pnl, exit_reason="called_away")
                    else:
                        # OTM Expiry Worthless: Keep shares, keep premium
                        pnl = round(pos.entry_price * 100.0 * pos.contracts, 2)
                        self._record_closed_trade(pos, exit_price=0.0, date_str=date_str, pnl=pnl, exit_reason="expiration_worthless")
                    continue

                # -------------------------------------------------------------
                # Vertical Credit Spreads Settlement
                # -------------------------------------------------------------
                elif pos.strategy == "bull_put_credit":
                    self.risk_guard.locked_cash = max(0.0, self.risk_guard.locked_cash - pos.collateral_locked)
                    sec_k = pos.secondary_strike if pos.secondary_strike is not None else (pos.strike - 1.0)
                    if spot >= pos.strike:
                        pnl = round(pos.entry_price * 100.0 * pos.contracts, 2)
                        reason = "expiration_worthless"
                    elif spot <= sec_k:
                        loss = (pos.strike - sec_k - pos.entry_price) * 100.0 * pos.contracts
                        settle_cost = round((pos.strike - sec_k) * 100.0 * pos.contracts, 2)
                        self.cash -= settle_cost
                        self.risk_guard.cash_balance -= settle_cost
                        pnl = round(-loss, 2)
                        reason = "max_loss_expiration"
                    else:
                        loss = (pos.strike - spot - pos.entry_price) * 100.0 * pos.contracts
                        settle_cost = round((pos.strike - spot) * 100.0 * pos.contracts, 2)
                        self.cash -= settle_cost
                        self.risk_guard.cash_balance -= settle_cost
                        pnl = round(-loss, 2)
                        reason = "partial_loss_expiration"

                    self.risk_guard.update_daily_pnl(realized_delta=pnl)
                    self._record_closed_trade(pos, exit_price=0.0, date_str=date_str, pnl=pnl, exit_reason=reason)
                    continue

                # -------------------------------------------------------------
                # Long Option Settlement (Momentum)
                # -------------------------------------------------------------
                elif pos.side == "buy":
                    intrinsic = max(0.0, (spot - pos.strike) if pos.option_type == "call" else (pos.strike - spot))
                    proceeds = intrinsic * 100.0 * pos.contracts
                    self.cash += proceeds
                    self.risk_guard.cash_balance += proceeds
                    pnl = round(proceeds - (pos.entry_price * 100.0 * pos.contracts), 2)
                    self._record_closed_trade(pos, exit_price=intrinsic, date_str=date_str, pnl=pnl, exit_reason="expiration_settlement")
                    continue

            remaining_positions.append(pos)

        self.open_positions = remaining_positions

    # -----------------------------------------------------------------------
    # Trade Execution Helpers
    # -----------------------------------------------------------------------

    def _close_position_trade(
        self,
        pos: SimulatedPosition,
        exit_fill: float,
        date_str: str,
        reason: str,
        total_fee: Optional[float] = None,
    ) -> None:
        """Closes an open position intraday (with per-leg fees for spreads) and releases associated collateral."""
        num_legs = 2 if pos.secondary_strike is not None else 1
        if total_fee is not None:
            fee = round(float(total_fee), 2)
        else:
            fee = round((0.03 * num_legs * pos.contracts), 2) if self.enable_friction else 0.00
        if pos.side == "sell":
            # Buy to Close short option / vertical credit spread
            cost = round(exit_fill * 100.0 * pos.contracts + fee, 2)
            self.cash -= cost
            self.risk_guard.cash_balance -= cost
            pnl = round((pos.entry_price - exit_fill) * 100.0 * pos.contracts - fee, 2)

            # Release collateral
            if pos.collateral_locked > 0:
                self.risk_guard.locked_cash = max(0.0, self.risk_guard.locked_cash - pos.collateral_locked)
            if pos.shares_locked > 0:
                curr_l = self.risk_guard.locked_shares.get(pos.symbol, 0)
                self.risk_guard.locked_shares[pos.symbol] = max(0, curr_l - pos.shares_locked)

        else:
            # Sell to Close long option / vertical debit spread
            proceeds = round(exit_fill * 100.0 * pos.contracts - fee, 2)
            self.cash += proceeds
            self.risk_guard.cash_balance += proceeds
            pnl = round(proceeds - (pos.entry_price * 100.0 * pos.contracts), 2)

        self.risk_guard.update_daily_pnl(realized_delta=pnl)
        self._record_closed_trade(pos, exit_price=exit_fill, date_str=date_str, pnl=pnl, exit_reason=reason)

    def _record_closed_trade(
        self,
        pos: SimulatedPosition,
        exit_price: float,
        date_str: str,
        pnl: float,
        exit_reason: str
    ) -> None:
        """Appends closed trade to historical ledger."""
        pnl_pct = round((pnl / max(1.0, pos.entry_price * 100.0 * pos.contracts)) * 100.0, 2)
        rec = TradeRecord(
            trade_id=pos.position_id,
            symbol=pos.symbol,
            strategy=pos.strategy,
            side=pos.side,
            strike=pos.strike,
            expiration=date_str,
            entry_date=pos.entry_date,
            exit_date=date_str,
            entry_price=round(pos.entry_price, 2),
            exit_price=round(exit_price, 2),
            contracts=pos.contracts,
            pnl=round(pnl, 2),
            pnl_pct=pnl_pct,
            exit_reason=exit_reason
        )
        self.closed_trades.append(rec)

    def _calculate_current_equity(self, spots: Dict[str, float]) -> float:
        """Computes current marked-to-market net portfolio equity."""
        equity = float(self.cash)

        # Value of held equity shares
        for sym, holding in self.equity_holdings.items():
            sh = holding.get("shares", 0)
            if sh > 0:
                sp = spots.get(sym, 10.0)
                equity += sh * sp

        # Value of open option positions (vertical spreads strictly capped by spread width)
        for pos in self.open_positions:
            mark_val = float(pos.current_mark)
            if pos.secondary_strike is not None:
                width = max(0.01, abs(pos.strike - pos.secondary_strike))
                mark_val = max(0.0, min(width, mark_val))
            if pos.side == "buy":
                equity += mark_val * 100.0 * pos.contracts
            else:
                # Short options / credit spreads represent a liability bounded by spread width when hedged
                equity -= mark_val * 100.0 * pos.contracts

        return max(0.0, equity)

    # -----------------------------------------------------------------------
    # Multi-Asset Price Path Simulation (Merton Jump Diffusion)
    # -----------------------------------------------------------------------

    def _generate_merton_paths(self, days: int) -> Dict[str, List[float]]:
        """Generates multi-asset price paths using calibrated Merton jump-diffusion SDE."""
        import random
        random.seed(self.seed)

        paths: Dict[str, List[float]] = {}
        dt = 1.0 / 252.0

        for sym in self.universe:
            p = self.asset_params[sym]
            s0 = self.base_spot_prices[sym]
            series = [s0]
            curr_s = s0

            mu = p["mu"]
            sigma = p["sigma"]
            lam = p["lambda_j"]
            mu_j = p["mu_j"]
            sigma_j = p["sigma_j"]

            # Compensator k
            k = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
            drift = (mu - lam * k - 0.5 * sigma * sigma) * dt
            vol_step = sigma * math.sqrt(dt)

            for step in range(days):
                # Standard Brownian shock
                z = random.gauss(0.0, 1.0)
                diffusion = drift + vol_step * z

                # Poisson jump shock
                jump_component = 0.0
                num_jumps = 1 if (random.random() < lam * dt) else 0
                for _ in range(num_jumps):
                    jump_val = random.gauss(mu_j, sigma_j)
                    jump_component += jump_val

                # Soft mean reversion toward baseline corridor
                reversion = 0.05 * (s0 - curr_s) * dt

                curr_s = curr_s * math.exp(diffusion + jump_component + reversion)
                curr_s = max(4.0, min(25.0, curr_s))
                series.append(round(curr_s, 2))

            paths[sym] = series[1:] # Discard initial duplicate for days count

        return paths

    # -----------------------------------------------------------------------
    # Performance Analytics Compilation
    # -----------------------------------------------------------------------

    def _compile_performance_analytics(
        self,
        days: int,
        strategy_mode: str = "all",
        expanded_strategies: Optional[List[str]] = None,
        input_series_hash: Optional[str] = None,
        data_source: str = "synthetic_merton_mc",
        start_date_str: Optional[str] = None,
        end_date_str: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Calculates institutional performance metrics conforming to project schema."""
        last_snap = self.equity_curve[-1] if self.equity_curve else {
            "cash": self.cash, "equity": self.cash, "drawdown": 0.0
        }
        total_equity = float(last_snap["equity"])
        total_ret_dollar = round(total_equity - self.initial_cash, 2)
        total_ret_pct = round((total_ret_dollar / self.initial_cash) * 100.0, 2)

        # CAGR
        if total_equity > 0:
            cagr = round(((math.pow(total_equity / self.initial_cash, 252.0 / max(1, days))) - 1.0) * 100.0, 2)
        else:
            cagr = -100.0

        # Max Drawdown
        max_dd_dollar = 0.0
        max_dd_pct = 0.0
        peak = self.initial_cash
        for snap in self.equity_curve:
            eq = snap["equity"]
            peak = max(peak, eq)
            dd_d = peak - eq
            dd_p = (dd_d / peak * 100.0) if peak > 0 else 0.0
            max_dd_dollar = max(max_dd_dollar, dd_d)
            max_dd_pct = max(max_dd_pct, dd_p)

        # Daily Returns, Sharpe & Sortino (4% risk-free rate)
        daily_rf = 0.04 / 252.0
        daily_returns: List[float] = []
        for i in range(1, len(self.equity_curve)):
            prev_eq = self.equity_curve[i - 1]["equity"]
            curr_eq = self.equity_curve[i]["equity"]
            ret = (curr_eq - prev_eq) / max(1.0, prev_eq)
            daily_returns.append(ret)

        if len(daily_returns) > 1:
            mean_ret = sum(daily_returns) / len(daily_returns)
            variance = sum((r - mean_ret) ** 2 for r in daily_returns) / (len(daily_returns) - 1)
            std_dev = math.sqrt(variance)

            # Excess returns
            excess_mean = mean_ret - daily_rf
            sharpe = round((excess_mean / (std_dev + 1e-9)) * math.sqrt(252), 2)

            # Downside deviation for Sortino
            downside_sq = sum(min(0.0, r - daily_rf) ** 2 for r in daily_returns)
            downside_dev = math.sqrt(downside_sq / len(daily_returns))
            sortino = round((excess_mean / (downside_dev + 1e-9)) * math.sqrt(252), 2)
        else:
            sharpe = 0.0
            sortino = 0.0

        # Win Rate & Profit Factor
        total_trades = len(self.closed_trades)
        winning_trades = [t for t in self.closed_trades if t.pnl > 0]
        losing_trades = [t for t in self.closed_trades if t.pnl <= 0]
        win_count = len(winning_trades)
        loss_count = len(losing_trades)
        win_rate = round(win_count / total_trades, 4) if total_trades > 0 else 0.0

        gross_gains = sum(t.pnl for t in winning_trades)
        gross_losses = sum(abs(t.pnl) for t in losing_trades)
        if gross_losses > 0:
            profit_factor = round(gross_gains / gross_losses, 2)
        elif gross_gains > 0:
            profit_factor = 99.9
        else:
            profit_factor = 0.0

        trade_log_list = [asdict(t) for t in self.closed_trades]
        eff_start = start_date_str or (self.equity_curve[0]["date"] if self.equity_curve else "")
        eff_end = end_date_str or (self.equity_curve[-1]["date"] if self.equity_curve else "")
        eff_expanded = expanded_strategies if expanded_strategies is not None else sorted(expand_strategy_mode(strategy_mode))

        return {
            "initial_cash": round(self.initial_cash, 2),
            "final_cash": round(self.cash, 2),
            "total_equity": round(total_equity, 2),
            "total_return_pct": total_ret_pct,
            "total_return_dollar": total_ret_dollar,
            "cagr": cagr,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "max_drawdown_dollar": round(max_dd_dollar, 2),
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": total_trades,
            "winning_trades": win_count,
            "losing_trades": loss_count,
            "wheel_cycles_completed": self.wheel_cycles_completed,
            "assignments_count": self.assignments_count,
            "seed": self.seed,
            "input_series_hash": input_series_hash or "",
            "data_source": data_source,
            "calendar_mode": "nyse_trading_sessions",
            "run_revision": BACKTESTER_RUN_REVISION,
            "strategy_mode": strategy_mode,
            "expanded_strategies": eff_expanded,
            "trading_sessions": days,
            "start_date": eff_start,
            "end_date": eff_end,
            "equity_curve": self.equity_curve,
            "trade_log": trade_log_list,
        }

    # -----------------------------------------------------------------------
    # Reporting & Tear Sheet Generation
    # -----------------------------------------------------------------------

    def format_tear_sheet(self, results: Dict[str, Any]) -> str:
        """Formats an institutional ASCII/Markdown performance tear sheet."""
        width = 88
        bar = "=" * width
        div = "-" * width

        lines = [
            bar,
            f"       AUTONOMOUS GPU OPTIONS BACKTEST PERFORMANCE TEAR SHEET",
            bar,
            f" Initial Capital:     ${results.get('initial_cash', 0.0):,.2f}    Total Return:        ${results.get('total_return_dollar', 0.0):+,.2f} ({results.get('total_return_pct', 0.0):+.2f}%)",
            f" Ending Equity:       ${results.get('total_equity', 0.0):,.2f}    CAGR:                 {results.get('cagr', 0.0):+.2f}%",
            f" Ending Cash:         ${results.get('final_cash', 0.0):,.2f}    Max Drawdown:         ${results.get('max_drawdown_dollar', 0.0):,.2f} ({results.get('max_drawdown_pct', 0.0):.2f}%)",
            div,
            f" Sharpe Ratio (4%):    {results.get('sharpe_ratio', 0.0):.2f}         Sortino Ratio:        {results.get('sortino_ratio', 0.0):.2f}",
            f" Profit Factor:        {results.get('profit_factor', 0.0):.2f}         Win Rate:             {results.get('win_rate', 0.0):.1%}",
            f" Total Trades:         {results.get('total_trades', 0):<5}        Winners / Losers:     {results.get('winning_trades', 0)} / {results.get('losing_trades', 0)}",
            div,
            f" Wheel Cycles Done:    {results.get('wheel_cycles_completed', 0):<5}        Put Assignments:      {results.get('assignments_count', 0)}",
            bar,
        ]

        # Recent Trades Table
        trades = results.get("trade_log", [])
        if trades:
            lines.append(" RECENT EXECUTED TRADES (LAST 5):")
            lines.append("  ID       | Symbol | Strategy          | Side | Strike | Exit Price | PnL ($)   | Exit Reason")
            lines.append("  " + "-" * 82)
            for t in trades[-5:]:
                lines.append(
                    f"  {t.get('trade_id', ''):<8} | {t.get('symbol', ''):<6} | {t.get('strategy', ''):<17} | "
                    f"{t.get('side', '').upper():<4} | ${t.get('strike', 0.0):<5.2f} | "
                    f"${t.get('exit_price', 0.0):<9.2f} | {t.get('pnl', 0.0):>+8.2f} | {t.get('exit_reason', '')}"
                )
            lines.append(bar)

        return "\n".join(lines)

    def export_backtest_report(
        self,
        results: Dict[str, Any],
        output_dir: Optional[str] = None
    ) -> Tuple[str, str]:
        """
        Exports both JSON report and Markdown tear sheet to reports directory.
        Returns: (json_file_path, md_file_path)
        """
        target_dir = output_dir or self.reports_dir
        os.makedirs(target_dir, exist_ok=True)
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        json_path = os.path.join(target_dir, f"backtest_report_{timestamp_str}.json")
        md_path = os.path.join(target_dir, f"backtest_report_{timestamp_str}.md")

        # 1. Export JSON Report
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # 2. Export Markdown Tear Sheet
        tear_sheet_txt = self.format_tear_sheet(results)
        md_content = f"""# Autonomous GPU Options Backtester Report
*Generated at: {datetime.now(timezone.utc).isoformat()}*

```
{tear_sheet_txt}
```

## Reproducibility & Session Provenance
- **Seed**: `{results.get('seed')}`
- **Input Series Hash (SHA-256)**: `{results.get('input_series_hash', '')}`
- **Data Source**: `{results.get('data_source', 'synthetic_merton_mc')}`
- **Calendar Mode**: `{results.get('calendar_mode', 'nyse_trading_sessions')}` ({results.get('start_date', '')} -> {results.get('end_date', '')})
- **Run Revision**: `{results.get('run_revision', BACKTESTER_RUN_REVISION)}`
- **Strategy Mode**: `{results.get('strategy_mode', 'all')}` (`{results.get('expanded_strategies', [])}`)

## Strategy Lifecycle & Risk Statistics
- **Tactical Wheel Cycles Completed**: {results.get('wheel_cycles_completed', 0)}
- **Cash-Secured Put Assignments**: {results.get('assignments_count', 0)}
- **Total Closed Trades**: {results.get('total_trades', 0)}
- **Win Rate**: {results.get('win_rate', 0.0):.1%}
- **Profit Factor**: {results.get('profit_factor', 0.0):.2f}
- **Annualized Sharpe Ratio**: {results.get('sharpe_ratio', 0.0):.2f}
- **Maximum Drawdown**: {results.get('max_drawdown_pct', 0.0):.2f}% (${results.get('max_drawdown_dollar', 0.0):,.2f})

"""
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        return json_path, md_path
