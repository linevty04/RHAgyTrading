"""
risk_guard.py - Autonomous GPU Options Trading Campaign Risk Guard (Milestone 4)

Provides high-integrity pre-trade cash risk budgeting, collateral locking lifecycle,
Naked Call Shield, Quarter-Kelly dynamic position sizing, defined-risk spread allocation,
intraday drawdown circuit breakers, and thread-safe portfolio protection.
Conforms strictly to ORIGINAL_REQUEST.md Requirement R4, PROJECT.md line 125,
and spec_miner_m4_contracts specifications.
"""

from __future__ import annotations

import math
import uuid
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


# ===========================================================================
# 1. Exception Hierarchy
# ===========================================================================

class RiskAssertionError(Exception):
    """Base exception raised when an order or allocation violates risk constraints."""
    pass


class NakedCallViolationError(RiskAssertionError):
    """Raised immediately when an uncovered (naked) short call order is attempted."""
    pass


class CollateralViolationError(RiskAssertionError):
    """Raised when an order lacks sufficient unencumbered cash or share collateral."""
    pass


class BudgetExceededError(RiskAssertionError):
    """Raised when an order breaches the hard $1,000 account capital ceiling."""
    pass


# ===========================================================================
# 2. Defensive Type Coercion Helpers
# ===========================================================================

def _safe_float(val: Any, default: float = 0.0) -> float:
    """Defensively coerces val to float, preventing NoneType/NaN/Inf crashes."""
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (ValueError, TypeError, OverflowError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    """Defensively coerces val to int, preventing NoneType crashes."""
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (ValueError, TypeError, OverflowError):
        return default


def _safe_str(val: Any, default: str = "") -> str:
    """Defensively coerces val to stripped string, preventing literal 'None' injection."""
    if val is None:
        return default
    s = str(val).strip()
    return default if s.lower() in ("none", "null", "") else s


def _leg_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Safely extracts the first non-None attribute or dict key from a leg object/dict without eager .get() evaluation."""
    if obj is None:
        return default
    is_dict = isinstance(obj, dict)
    for name in names:
        val = obj.get(name) if is_dict else getattr(obj, name, None)
        if val is not None and str(val).strip().lower() not in ("none", "null", ""):
            return val
    return default


def _infer_vertical_direction(short_leg: Any, long_leg: Any, order_dict: Dict[str, Any], strat_type: str, k_short: float, k_long: float) -> str:
    """Infers 'credit' vs 'debit' for a 2-leg vertical spread, distinguishing call vs put verticals."""
    direction = str(order_dict.get("direction", "") or "").lower()
    if direction in ("credit", "debit"):
        return direction
    if "credit" in strat_type or "bull_put" in strat_type or "bear_call" in strat_type:
        return "credit"
    if "debit" in strat_type or "bull_call" in strat_type or "bear_put" in strat_type:
        return "debit"
    raw_opt = (
        _leg_field(short_leg, "option_type")
        or _leg_field(long_leg, "option_type")
        or order_dict.get("option_type")
        or ""
    )
    opt_type = str(raw_opt).strip().lower()
    if not opt_type:
        opt_id = (
            _safe_str(_leg_field(short_leg, "option_id", default=""))
            + " "
            + _safe_str(_leg_field(long_leg, "option_id", default=""))
        ).lower()
        if "call" in strat_type or "call" in opt_id:
            opt_type = "call"
        else:
            opt_type = "put"
    if opt_type == "call":
        # Bear Call Credit Spread has k_short < k_long; Bull Call Debit Spread has k_short > k_long
        return "credit" if k_short < k_long else "debit"
    # Bull Put Credit Spread has k_short > k_long; Bear Put Debit Spread has k_short < k_long
    return "credit" if k_short > k_long else "debit"


# ===========================================================================
# 3. Data Structures & Serialization Schemas
# ===========================================================================

@dataclass
class RiskBudgetState:
    """
    Strongly typed, dictionary-subscriptable snapshot of the portfolio risk budget.
    Supports both direct attribute access and dictionary subscripting (state['locked_cash']).
    """
    max_capital: float = 1000.0
    cash_balance: float = 1000.0
    locked_cash: float = 0.0
    available_cash: float = 1000.0
    locked_shares: Dict[str, int] = field(default_factory=dict)
    active_positions_count: int = 0
    daily_realized_pnl: float = 0.0
    daily_unrealized_pnl: float = 0.0
    circuit_breaker_active: bool = False
    circuit_breaker_reason: str = ""
    circuit_breaker_threshold: float = -150.0
    total_committed_risk: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_capital": round(self.max_capital, 2),
            "cash_balance": round(self.cash_balance, 2),
            "locked_cash": round(self.locked_cash, 2),
            "available_cash": round(self.available_cash, 2),
            "locked_shares": dict(self.locked_shares),
            "locked_shares_total": sum(self.locked_shares.values()),
            "active_positions_count": int(self.active_positions_count),
            "daily_realized_pnl": round(self.daily_realized_pnl, 2),
            "daily_unrealized_pnl": round(self.daily_unrealized_pnl, 2),
            "circuit_breaker_active": bool(self.circuit_breaker_active),
            "circuit_breaker_reason": str(self.circuit_breaker_reason),
            "circuit_breaker_threshold": round(self.circuit_breaker_threshold, 2),
            "total_committed_risk": round(self.total_committed_risk, 2),
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)


@dataclass
class CollateralLockRecord:
    """
    Tracks an individual collateral lock reservation for an order or open position.
    Dictionary-subscriptable with full alias and metadata support.
    """
    lock_id: str
    order_id: str
    symbol: str
    lock_type: str = "cash"                # 'cash', 'shares', or 'composite'
    amount: float = 0.0                    # general numeric amount
    cash_locked: float = 0.0
    shares_locked: int = 0
    contracts: int = 1
    strike: Optional[float] = None
    strategy_type: str = "option"
    status: str = "locked"                 # 'pending', 'locked', 'released', 'cancelled', 'expired'
    active: bool = True
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    released_at: Optional[str] = None
    order_ref_id: Optional[str] = None
    legs: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def state(self) -> str:
        return self.status

    @state.setter
    def state(self, val: str) -> None:
        self.status = val

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lock_id": self.lock_id,
            "order_id": self.order_id,
            "order_ref_id": self.order_ref_id or self.order_id,
            "symbol": self.symbol,
            "lock_type": self.lock_type,
            "amount": round(self.amount, 2),
            "cash_locked": round(self.cash_locked, 2),
            "shares_locked": int(self.shares_locked),
            "contracts": int(self.contracts),
            "strike": self.strike,
            "strategy_type": self.strategy_type,
            "status": self.status,
            "state": self.status,
            "active": bool(self.active),
            "timestamp": self.timestamp,
            "created_at": self.created_at,
            "released_at": self.released_at,
            "legs": list(self.legs),
            "metadata": dict(self.metadata),
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)


@dataclass
class AllocationDecision:
    """
    Container for pre-trade allocation queries.
    Provides attribute access, dict subscripting, and structured serialization.
    """
    approved: bool
    allocated_amount: float = 0.0
    allocated_quantity: int = 0
    reason: str = ""
    decision_code: str = ""
    lock_id: Optional[str] = None
    risk_state: Optional[Dict[str, Any]] = None

    @property
    def allowed(self) -> bool:
        return self.approved

    @allowed.setter
    def allowed(self, val: bool) -> None:
        self.approved = val

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approved": bool(self.approved),
            "allowed": bool(self.approved),
            "allocated_amount": round(self.allocated_amount, 2),
            "allocated_quantity": int(self.allocated_quantity),
            "reason": self.reason,
            "decision_code": self.decision_code,
            "lock_id": self.lock_id,
            "risk_state": self.risk_state,
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)


# ===========================================================================
# 4. OptionsRiskGuard Implementation
# ===========================================================================

class OptionsRiskGuard:
    """
    Authoritative Cash Risk Budgeting, Collateral Locks & Portfolio Guard Engine.
    Enforces the $1,000 cash ceiling, 100% cash backing for CSPs, 100 shares backing
    for Covered Calls, Naked Call Shield, Quarter-Kelly dynamic sizing, defined-risk
    vertical spreads, and intraday drawdown circuit breakers.
    Thread-safe via threading.RLock().
    """

    def __init__(
        self,
        max_capital: float = 1000.0,
        cash_balance: Optional[float] = None,
        max_cash_budget: Optional[float] = None,
        circuit_breaker_limit: float = -150.0,
        daily_loss_limit: Optional[float] = None,
        max_concurrent_positions: int = 3,
        min_debit_clamp: float = 100.0,
        max_debit_clamp: float = 250.0,
    ) -> None:
        self._lock = threading.RLock()

        # Handle max_cash_budget alias from PROJECT.md
        if max_cash_budget is not None:
            max_capital = max_cash_budget

        self.max_capital: float = round(float(max_capital), 2)

        # Clamping initial cash balance to max_capital
        raw_cash = cash_balance if cash_balance is not None else self.max_capital
        self.cash_balance: float = min(self.max_capital, round(float(raw_cash), 2))

        # Core collateral and share reserves
        self.locked_cash: float = 0.0
        self.locked_shares: Dict[str, int] = {}
        self.equity_holdings: Dict[str, int] = {}

        # Circuit breakers & limits
        if daily_loss_limit is not None:
            self.circuit_breaker_limit: float = -abs(float(daily_loss_limit))
        else:
            self.circuit_breaker_limit: float = float(circuit_breaker_limit)

        self.max_concurrent_positions: int = int(max_concurrent_positions)
        self.min_debit_clamp: float = float(min_debit_clamp)
        self.max_debit_clamp: float = float(max_debit_clamp)

        # Intraday PnL tracking & external ledger halt synchronization
        self.daily_realized_pnl: float = 0.0
        self.daily_unrealized_pnl: float = 0.0
        self.circuit_breaker_active: bool = False
        self.circuit_breaker_reason: str = ""
        self._external_halted: bool = False
        self._external_halt_reason: str = ""

        # Lock storage & position tracking
        self.locks: Dict[str, CollateralLockRecord] = {}
        self.order_to_lock: Dict[str, str] = {}
        self.active_positions: Dict[str, Dict[str, Any]] = {}

    # -----------------------------------------------------------------------
    # State Accessors & Halt Synchronization Properties
    # -----------------------------------------------------------------------

    @property
    def is_halted(self) -> bool:
        """Synchronized halt flag reflecting either PnL circuit breaker or external ledger halt."""
        with self._lock:
            return bool(self.circuit_breaker_active or self._external_halted)

    @is_halted.setter
    def is_halted(self, val: bool) -> None:
        with self._lock:
            flag = bool(val)
            self._external_halted = flag
            if flag:
                self.circuit_breaker_active = True
                if not self.circuit_breaker_reason:
                    self.circuit_breaker_reason = self._external_halt_reason or "External ledger halt active"
            else:
                self._external_halt_reason = ""
                self.circuit_breaker_active = False
                self.circuit_breaker_reason = ""
                self.check_circuit_breakers()

    @property
    def halt_reason(self) -> str:
        with self._lock:
            return str(self.circuit_breaker_reason or self._external_halt_reason)

    @halt_reason.setter
    def halt_reason(self, val: str) -> None:
        with self._lock:
            reason_s = _safe_str(val, "")
            self._external_halt_reason = reason_s
            if reason_s and (self._external_halted or self.circuit_breaker_active):
                self.circuit_breaker_reason = reason_s

    def get_available_cash(self) -> float:
        """Returns liquid unencumbered cash available for new allocations."""
        with self._lock:
            return max(0.0, round(self.cash_balance - self.locked_cash, 2))

    def get_risk_budget_state(self) -> Dict[str, Any]:
        """
        Reports comprehensive serialized risk budget state matching RiskBudgetState schema.
        """
        with self._lock:
            self.check_circuit_breakers()
            state = RiskBudgetState(
                max_capital=self.max_capital,
                cash_balance=self.cash_balance,
                locked_cash=self.locked_cash,
                available_cash=self.get_available_cash(),
                locked_shares=dict(self.locked_shares),
                active_positions_count=len(self.active_positions),
                daily_realized_pnl=self.daily_realized_pnl,
                daily_unrealized_pnl=self.daily_unrealized_pnl,
                circuit_breaker_active=self.circuit_breaker_active,
                circuit_breaker_reason=self.circuit_breaker_reason,
                circuit_breaker_threshold=self.circuit_breaker_limit,
                total_committed_risk=self.locked_cash,
            )
            return state.to_dict()

    # -----------------------------------------------------------------------
    # Circuit Breaker & Intraday PnL Monitoring
    # -----------------------------------------------------------------------

    def check_circuit_breakers(self) -> Tuple[bool, str]:
        """
        Checks if external ledger halt is active or if net daily loss (realized + unrealized)
        reaches or exceeds the daily loss limit. Trips circuit breaker if breached.
        """
        with self._lock:
            net_daily_pnl = round(self.daily_realized_pnl + self.daily_unrealized_pnl, 2)
            if net_daily_pnl <= self.circuit_breaker_limit + 1e-6:
                self.circuit_breaker_active = True
                loss = abs(net_daily_pnl)
                limit = abs(self.circuit_breaker_limit)
                self.circuit_breaker_reason = (
                    f"Circuit breaker active: daily loss ${loss:.2f} reached or exceeded limit of ${limit:.2f}"
                )
                return True, self.circuit_breaker_reason
            if self._external_halted:
                self.circuit_breaker_active = True
                self.circuit_breaker_reason = (
                    self._external_halt_reason or self.circuit_breaker_reason or "External ledger halt active"
                )
                return True, self.circuit_breaker_reason
            return self.circuit_breaker_active, self.circuit_breaker_reason

    def update_unrealized_pnl(self, positions_mark_data: List[Dict[str, Any]]) -> None:
        """
        Updates floating mark-to-market unrealized PnL from latest quote marks.
        Re-evaluates circuit breaker.
        """
        with self._lock:
            total_unrealized = 0.0
            for mark in positions_mark_data:
                u_pnl = _safe_float(mark.get("unrealized_pnl", mark.get("pnl", 0.0)))
                total_unrealized += u_pnl
            self.daily_unrealized_pnl = round(total_unrealized, 2)
            self.check_circuit_breakers()

    def update_daily_pnl(self, realized_delta: float = 0.0, unrealized_val: Optional[float] = None) -> None:
        """Updates realized and unrealized PnL and re-evaluates circuit breaker."""
        with self._lock:
            self.daily_realized_pnl = round(self.daily_realized_pnl + _safe_float(realized_delta), 2)
            if unrealized_val is not None:
                self.daily_unrealized_pnl = round(_safe_float(unrealized_val), 2)
            self.check_circuit_breakers()

    def reset_daily_stats(self) -> None:
        """Resets daily realized PnL, unrealized PnL, and circuit breaker for next session."""
        with self._lock:
            self.daily_realized_pnl = 0.0
            self.daily_unrealized_pnl = 0.0
            self.circuit_breaker_active = False
            self.circuit_breaker_reason = ""
            self._external_halted = False
            self._external_halt_reason = ""

    # -----------------------------------------------------------------------
    # Hard Capital Ceiling Assertion
    # -----------------------------------------------------------------------

    def assert_total_cash_risk(
        self,
        proposed_risk: float,
        current_committed_risk: Optional[float] = None
    ) -> None:
        """
        Raises RiskAssertionError immediately if proposed + committed risk > max_capital ($1,000.0).
        """
        prop = _safe_float(proposed_risk, 0.0)
        curr = _safe_float(
            current_committed_risk if current_committed_risk is not None else self.locked_cash,
            0.0
        )
        if prop < -1e-6 or curr < -1e-6:
            raise RiskAssertionError("Risk amounts cannot be negative.")

        total = round(prop + curr, 2)
        if total > self.max_capital + 1e-4:
            raise RiskAssertionError(
                f"Total cash risk ${total:.2f} exceeds hard capital ceiling ${self.max_capital:.2f}."
            )

    # -----------------------------------------------------------------------
    # Quarter-Kelly Dynamic Position Sizing
    # -----------------------------------------------------------------------

    def compute_quarter_kelly_size(
        self,
        pop: float,
        win_loss_ratio: float,
        available_budget: Optional[float] = None
    ) -> float:
        """
        Computes Quarter-Kelly dollar position size:
            f* = 0.25 * ((p * b - (1 - p)) / b)
        Rules:
        - If edge <= 0: returns 0.0.
        - If available budget < $100.0: returns 0.0.
        - Clamped strictly within [$100.00, $250.00].
        """
        p = _safe_float(pop, 0.0)
        b = _safe_float(win_loss_ratio, 0.0)
        budget = _safe_float(
            available_budget if available_budget is not None else self.get_available_cash(),
            0.0
        )

        if p <= 0.0 or p >= 1.0 or b <= 1e-9:
            return 0.0

        q = 1.0 - p
        edge = p * b - q
        if edge <= 0.0:
            return 0.0

        if budget < self.min_debit_clamp:
            return 0.0

        f_full = edge / b
        f_quarter = 0.25 * f_full
        raw_debit = f_quarter * budget

        clamped = min(self.max_debit_clamp, max(self.min_debit_clamp, raw_debit))
        final = min(clamped, budget)
        return round(final, 2)

    def compute_quarter_kelly(
        self,
        pop: float,
        win_loss_ratio: Optional[float] = None,
        *,
        ask_price: float = 0.0,
        expected_ev_dollars: Optional[float] = None,
        sl_pct: float = 0.30,
        available_budget: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Unified Quarter-Kelly sizing calculator supporting both explicit payoff ratio b
        and conditional payoff ratio b = (EV/L + (1 - p)) / p derived from dollar EV and stop-loss L.
        """
        with self._lock:
            cb_tripped, _ = self.check_circuit_breakers()
            p = _safe_float(pop, 0.0)
            budget = _safe_float(
                available_budget if available_budget is not None else self.get_available_cash(),
                0.0,
            )
            if cb_tripped or p <= 0.0 or p >= 1.0:
                return {"kelly_f": 0.0, "allocated_usd": 0.0, "win_loss_ratio": 0.0, "approved": False}

            if win_loss_ratio is not None:
                b = _safe_float(win_loss_ratio, 0.0)
            elif expected_ev_dollars is not None:
                loss_unit = max(1.0, _safe_float(ask_price, 1.0) * 100.0 * max(0.10, min(1.0, _safe_float(sl_pct, 0.30))))
                b = ((_safe_float(expected_ev_dollars, 0.0) / loss_unit) + (1.0 - p)) / p
            else:
                b = 0.0

            if b <= 1e-9:
                return {"kelly_f": 0.0, "allocated_usd": 0.0, "win_loss_ratio": round(max(0.0, b), 4), "approved": False}

            edge = p * b - (1.0 - p)
            if edge <= 0.0:
                return {"kelly_f": 0.0, "allocated_usd": 0.0, "win_loss_ratio": round(b, 4), "approved": False}

            f_quarter = 0.25 * (edge / b)
            alloc_usd = self.compute_quarter_kelly_size(p, b, budget)
            return {
                "kelly_f": round(f_quarter, 5),
                "allocated_usd": alloc_usd,
                "win_loss_ratio": round(b, 4),
                "approved": bool(alloc_usd > 0.0),
            }

    def can_allocate_momentum_debit(
        self,
        debit_amount: float,
        pop: float,
        b_ratio: float
    ) -> Tuple[bool, float, str]:
        """
        Evaluates and sizes a directional momentum long option debit via Quarter-Kelly.
        Returns (approved, allocated_dollar_amount, reason).
        """
        with self._lock:
            self.check_circuit_breakers()
            if self.circuit_breaker_active:
                return False, 0.0, f"Circuit breaker active: {self.circuit_breaker_reason or 'daily loss exceeds -$150.00'}"

            if len(self.active_positions) >= self.max_concurrent_positions:
                return False, 0.0, f"Max concurrent positions limit ({self.max_concurrent_positions}) reached"

            p = _safe_float(pop, 0.0)
            b = _safe_float(b_ratio, 0.0)
            if p <= 0.0 or p >= 1.0 or b <= 1e-9:
                return False, 0.0, f"Invalid mathematical parameters: pop={p}, b_ratio={b}"

            edge = p * b - (1.0 - p)
            if edge <= 0.0:
                return False, 0.0, "Negative or zero mathematical edge (Quarter-Kelly <= 0)"

            avail = self.get_available_cash()
            if avail < self.min_debit_clamp:
                return False, 0.0, f"Available cash below minimum trade size (${self.min_debit_clamp:.2f})"

            size = self.compute_quarter_kelly_size(p, b, avail)
            if size <= 0.0:
                return False, 0.0, "Quarter-Kelly allocation returned $0.00"

            debit = _safe_float(debit_amount, 0.0)
            if debit > self.max_debit_clamp:
                return False, 0.0, f"Requested debit ${debit:.2f} exceeds cap of ${self.max_debit_clamp:.2f}"
            if debit > avail:
                return False, 0.0, f"Insufficient cash: requires ${debit:.2f}, available ${avail:.2f}"

            return True, size, "Approved"

    # -----------------------------------------------------------------------
    # Cash-Secured Puts (CSPs) Allocation
    # -----------------------------------------------------------------------

    def can_allocate_csp(self, strike: float, contracts: int = 1) -> Tuple[bool, str]:
        """
        Validates 100% cash backing for Cash-Secured Puts:
        Requires 100.0 * strike * contracts <= available_cash and within $1,000 ceiling.
        """
        with self._lock:
            self.check_circuit_breakers()
            if self.circuit_breaker_active:
                return False, f"Circuit breaker active: {self.circuit_breaker_reason or 'daily loss exceeds -$150.00'}"

            if len(self.active_positions) >= self.max_concurrent_positions:
                return False, f"Max concurrent positions limit ({self.max_concurrent_positions}) reached"

            s = _safe_float(strike, 0.0)
            c = _safe_int(contracts, 0)
            if s <= 0.0 or c <= 0:
                return False, "Invalid strike or contracts: strike and contracts must be positive."

            required = round(100.0 * s * c, 2)
            avail = self.get_available_cash()

            if required > avail:
                return False, f"Insufficient cash collateral: requires ${required:.2f}, available ${avail:.2f}"

            if round(self.locked_cash + required, 2) > self.max_capital + 1e-4:
                return False, f"Exceeds max budget ceiling ${self.max_capital:.2f}: total committed would be ${self.locked_cash + required:.2f}"

            return True, "Approved"

    # -----------------------------------------------------------------------
    # Covered Calls & Naked Call Shield
    # -----------------------------------------------------------------------

    def can_allocate_covered_call(
        self,
        symbol_or_strike: Union[str, float] = "",
        shares_held_or_contracts: Union[int, float] = 0,
        contracts_or_held_shares: int = 1,
        cost_basis: Optional[float] = None,
        *,
        symbol: Optional[str] = None,
        shares_held: Optional[int] = None,
        contracts: Optional[int] = None,
        strike: Optional[float] = None,
        held_shares: Optional[int] = None,
        **kwargs: Any
    ) -> Tuple[bool, str]:
        """
        Validates 100-share backing per short call contract and strike >= cost_basis.
        Supports dual signatures:
            (symbol, shares_held, contracts)
            (strike, contracts, held_shares, cost_basis)
        """
        with self._lock:
            self.check_circuit_breakers()
            if self.circuit_breaker_active:
                return False, f"Circuit breaker active: {self.circuit_breaker_reason or 'daily loss exceeds -$150.00'}"

            if len(self.active_positions) >= self.max_concurrent_positions:
                return False, f"Max concurrent positions limit ({self.max_concurrent_positions}) reached"

            # Parse polymorphic signature
            target_symbol = ""
            target_shares = 0
            target_contracts = 1
            target_strike: Optional[float] = None
            target_cost_basis: Optional[float] = cost_basis

            if isinstance(symbol_or_strike, str):
                target_symbol = symbol_or_strike
                target_shares = int(shares_held_or_contracts)
                target_contracts = int(contracts_or_held_shares)
            else:
                target_strike = _safe_float(symbol_or_strike)
                target_contracts = _safe_int(shares_held_or_contracts, 1)
                target_shares = _safe_int(contracts_or_held_shares, 0)

            # Override with explicit keyword arguments if provided
            if symbol is not None:
                target_symbol = symbol
            if shares_held is not None:
                target_shares = shares_held
            if held_shares is not None:
                target_shares = held_shares
            if contracts is not None:
                target_contracts = contracts
            if strike is not None:
                target_strike = strike

            target_symbol = _safe_str(target_symbol, "DEFAULT").upper()
            if target_contracts <= 0:
                return False, "Invalid contracts: contracts must be positive."

            needed = 100 * target_contracts
            locked = self.locked_shares.get(target_symbol, 0)
            avail_shares = target_shares - locked

            if avail_shares < needed:
                return False, f"Insufficient shares: requires {needed} shares of {target_symbol}, available {avail_shares}"

            if target_strike is not None and target_cost_basis is not None and target_cost_basis > 0.0:
                if target_strike < target_cost_basis:
                    return False, f"Strike (${target_strike:.2f}) is below cost basis (${target_cost_basis:.2f}): selling below cost basis violated."

            return True, "Approved"

    # -----------------------------------------------------------------------
    # Defined-Risk Vertical Spreads (Level 3)
    # -----------------------------------------------------------------------

    def can_allocate_debit_spread(self, max_loss: float, quantity: int = 1) -> Tuple[bool, str]:
        """Validates defined-risk debit spread allocation (max_loss <= available_cash)."""
        with self._lock:
            self.check_circuit_breakers()
            if self.circuit_breaker_active:
                return False, f"Circuit breaker active: {self.circuit_breaker_reason or 'daily loss exceeds -$150.00'}"

            if len(self.active_positions) >= self.max_concurrent_positions:
                return False, f"Max concurrent positions limit ({self.max_concurrent_positions}) reached"

            qty = _safe_int(quantity, 1)
            loss = _safe_float(max_loss, 0.0) * (qty if max_loss < 1000.0 and qty > 1 else 1.0)
            loss = round(loss, 2)

            if loss <= 0.0:
                return False, f"Invalid debit spread max loss ${loss:.2f} <= 0"

            avail = self.get_available_cash()
            if loss > avail:
                return False, f"Insufficient cash for debit spread: requires ${loss:.2f}, available ${avail:.2f}"

            if round(self.locked_cash + loss, 2) > self.max_capital + 1e-4:
                return False, f"Debit spread exceeds account ceiling of ${self.max_capital:.2f}"

            return True, "Approved"

    def can_allocate_credit_spread(
        self,
        spread_width: float,
        net_credit: float,
        quantity: int = 1
    ) -> Tuple[bool, str]:
        """
        Validates defined-risk credit spread allocation:
            Max Loss = (spread_width - net_credit) * 100 * quantity <= available_cash
        """
        with self._lock:
            self.check_circuit_breakers()
            if self.circuit_breaker_active:
                return False, f"Circuit breaker active: {self.circuit_breaker_reason or 'daily loss exceeds -$150.00'}"

            if len(self.active_positions) >= self.max_concurrent_positions:
                return False, f"Max concurrent positions limit ({self.max_concurrent_positions}) reached"

            w = _safe_float(spread_width, 0.0)
            cred = _safe_float(net_credit, 0.0)
            qty = _safe_int(quantity, 1)

            if w <= 0.0 or cred <= 0.0 or qty <= 0:
                return False, "Invalid credit spread parameters: width, credit, and quantity must be positive."
            if cred >= w:
                return False, f"Net credit ${cred:.2f} >= spread width ${w:.2f}"

            max_loss = round((w - cred) * 100.0 * qty, 2)
            avail = self.get_available_cash()
            if max_loss > avail:
                return False, f"Insufficient cash for credit spread: requires ${max_loss:.2f}, available ${avail:.2f}"

            if round(self.locked_cash + max_loss, 2) > self.max_capital + 1e-4:
                return False, f"Credit spread exceeds account ceiling of ${self.max_capital:.2f}"

            return True, "Approved"

    # -----------------------------------------------------------------------
    # Collateral Backing Query (Non-throwing)
    # -----------------------------------------------------------------------

    def check_collateral_backing(
        self,
        order: Union[Dict[str, Any], Any],
        portfolio: Optional[Union[Dict[str, Any], Any]] = None
    ) -> bool:
        """Verifies collateral backing without raising exceptions."""
        try:
            return self.validate_order(order, portfolio)
        except Exception:
            return False

    # -----------------------------------------------------------------------
    # Master Order Validator & Naked Call Shield
    # -----------------------------------------------------------------------

    def validate_order(
        self,
        proposed_order: Union[Dict[str, Any], Any],
        current_portfolio: Optional[Union[Dict[str, Any], Any]] = None
    ) -> bool:
        """
        Validates proposed order against all risk rules, hard capital ceiling,
        and Naked Call Shield. Raises RiskAssertionError (or subclass) on violation.
        """
        with self._lock:
            order_dict = proposed_order if isinstance(proposed_order, dict) else getattr(proposed_order, "__dict__", {})
            legs = order_dict.get("legs", [])
            qty = _safe_int(order_dict.get("quantity", 1), 1)
            strat_type = _safe_str(order_dict.get("strategy_type", "")).lower()

            if qty <= 0:
                raise RiskAssertionError(f"Order quantity must be positive integer >= 1, got {qty}")

            # Check if order is opening or closing
            has_open_leg = False
            for leg in legs:
                eff = str(_leg_field(leg, "position_effect", default="open")).lower()
                if eff == "open":
                    has_open_leg = True
                    break

            if has_open_leg:
                self.check_circuit_breakers()
                if self.circuit_breaker_active:
                    raise RiskAssertionError(f"Circuit breaker active: {self.circuit_breaker_reason or 'daily loss exceeds -$150.00'}")

                if len(self.active_positions) >= self.max_concurrent_positions:
                    raise RiskAssertionError(f"Max concurrent positions limit ({self.max_concurrent_positions}) reached")

            sym = _safe_str(order_dict.get("symbol", order_dict.get("chain_symbol", ""))).upper()

            # Single leg order
            if len(legs) == 1:
                leg = legs[0]
                side = str(_leg_field(leg, "side", default="")).lower()
                eff = str(_leg_field(leg, "position_effect", default="open")).lower()
                
                # Deduce option type
                raw_opt = _leg_field(leg, "option_type", default=order_dict.get("option_type", getattr(proposed_order, "option_type", "")))
                opt_id = _safe_str(_leg_field(leg, "option_id", default="")).lower()
                opt_type = str(raw_opt).lower() if raw_opt else ""
                if not opt_type:
                    if "cc" in strat_type or "call" in strat_type:
                        opt_type = "call"
                    elif "call" in opt_id:
                        opt_type = "call"
                    elif "put" in opt_id:
                        opt_type = "put"
                    else:
                        opt_type = "put"

                strike = _safe_float(_leg_field(leg, "strike_price", "strike", default=order_dict.get("strike", 0.0)))
                price = _safe_float(order_dict.get("price", 0.0))

                # Closing orders always permitted
                if eff == "close":
                    return True

                # Short Call -> Naked Call Shield
                if side == "sell" and opt_type == "call":
                    held_shares = 0
                    if current_portfolio:
                        eq_dict = current_portfolio.get("equity_positions", current_portfolio.get("positions", {}))
                        if isinstance(eq_dict, dict):
                            val = eq_dict.get(sym, 0)
                            held_shares = val.get("shares", val.get("quantity", 0)) if isinstance(val, dict) else _safe_int(val, 0)
                        elif isinstance(eq_dict, list):
                            for p in eq_dict:
                                if _safe_str(p.get("symbol", "")).upper() == sym:
                                    held_shares = _safe_int(p.get("shares", p.get("quantity", 0)), 0)
                                    break
                    if held_shares == 0 and sym in self.equity_holdings:
                        held_shares = self.equity_holdings[sym]

                    locked = self.locked_shares.get(sym, 0)
                    uncommitted = held_shares - locked
                    needed = 100 * qty

                    if uncommitted < needed:
                        raise NakedCallViolationError(
                            f"Naked Call Shield: Attempted to sell {qty} call contracts on {sym} "
                            f"requiring {needed} uncommitted shares, but only {uncommitted} available."
                        )

                # Short Put -> Cash-Secured Put
                elif side == "sell" and opt_type == "put":
                    req_cash = round(100.0 * strike * qty, 2)
                    avail = self.get_available_cash()
                    if req_cash > avail:
                        raise RiskAssertionError(
                            f"Insufficient cash collateral: requires ${req_cash:.2f}, available ${avail:.2f}"
                        )
                    self.assert_total_cash_risk(req_cash, self.locked_cash)

                # Long Option -> Momentum Debit
                elif side == "buy":
                    debit = round(price * 100.0 * qty, 2)
                    if debit > self.max_debit_clamp + 1e-4:
                        raise RiskAssertionError(f"Debit outlay ${debit:.2f} exceeds cap of ${self.max_debit_clamp:.2f}")
                    if debit > self.get_available_cash():
                        raise RiskAssertionError(f"Insufficient cash: requires ${debit:.2f}, available ${self.get_available_cash():.2f}")
                    self.assert_total_cash_risk(debit, self.locked_cash)

            # Multi-leg vertical spread
            elif len(legs) == 2:
                short_leg = next((l for l in legs if str(_leg_field(l, "side", default="")).lower() == "sell"), None)
                long_leg = next((l for l in legs if str(_leg_field(l, "side", default="")).lower() == "buy"), None)

                if not short_leg or not long_leg:
                    raise RiskAssertionError("Vertical spread requires 1 short leg and 1 long leg.")

                k_short = _safe_float(_leg_field(short_leg, "strike", "strike_price", default=0.0))
                k_long = _safe_float(_leg_field(long_leg, "strike", "strike_price", default=0.0))
                width = abs(k_short - k_long)
                if width <= 0.0:
                    raise RiskAssertionError("Invalid spread width: strikes must be distinct.")

                direction = _infer_vertical_direction(short_leg, long_leg, order_dict, strat_type, k_short, k_long)

                price = _safe_float(order_dict.get("price", 0.0))

                if direction == "credit":
                    max_loss = round((width - price) * 100.0 * qty, 2) if price > 0.0 else round(width * 100.0 * qty, 2)
                else:
                    max_loss = round(price * 100.0 * qty, 2) if price > 0.0 else round(width * 100.0 * qty, 2)

                if max_loss > self.get_available_cash():
                    raise RiskAssertionError(
                        f"Insufficient cash for spread collateral: requires ${max_loss:.2f}, available ${self.get_available_cash():.2f}"
                    )
                self.assert_total_cash_risk(max_loss, self.locked_cash)

            return True

    # -----------------------------------------------------------------------
    # Collateral Lifecycle (Lock & Release)
    # -----------------------------------------------------------------------

    def lock_collateral_for_order(self, order_payload: Union[Dict[str, Any], Any]) -> bool:
        """
        Locks cash or share collateral for a proposed order.
        Thread-safe and idempotent based on ref_id / order_id.
        """
        with self._lock:
            order_dict = order_payload if isinstance(order_payload, dict) else getattr(order_payload, "__dict__", {})
            ref_id = _safe_str(order_dict.get("ref_id", order_dict.get("order_id", "")))
            if not ref_id:
                ref_id = f"ord-{uuid.uuid4().hex[:10]}"

            # Idempotency check: if already locked, do not double-lock
            if ref_id in self.order_to_lock:
                existing_lock_id = self.order_to_lock[ref_id]
                rec = self.locks.get(existing_lock_id)
                if rec and rec.active:
                    return True

            # Validate order risk constraints
            self.validate_order(order_dict)

            legs = order_dict.get("legs", [])
            qty = _safe_int(order_dict.get("quantity", 1), 1)
            sym = _safe_str(order_dict.get("symbol", order_dict.get("chain_symbol", "DEFAULT"))).upper()
            strat_type = _safe_str(order_dict.get("strategy_type", "option")).lower()
            price = _safe_float(order_dict.get("price", 0.0))

            cash_to_lock = 0.0
            shares_to_lock = 0
            strike_val: Optional[float] = None

            if len(legs) == 1:
                leg = legs[0]
                side = str(_leg_field(leg, "side", default="")).lower()
                raw_opt = _leg_field(leg, "option_type", default=order_dict.get("option_type", getattr(order_payload, "option_type", "")))
                opt_id = _safe_str(_leg_field(leg, "option_id", default="")).lower()
                opt_type = str(raw_opt).lower() if raw_opt else ""
                if not opt_type:
                    if "cc" in strat_type or "call" in strat_type:
                        opt_type = "call"
                    elif "call" in opt_id:
                        opt_type = "call"
                    elif "put" in opt_id:
                        opt_type = "put"
                    else:
                        opt_type = "put"

                strike_val = _safe_float(_leg_field(leg, "strike_price", "strike", default=order_dict.get("strike", 0.0)))

                if side == "sell":
                    if opt_type == "put":
                        cash_to_lock = round(100.0 * strike_val * qty, 2)
                    elif opt_type == "call":
                        shares_to_lock = 100 * qty
                elif side == "buy":
                    cash_to_lock = round(price * 100.0 * qty, 2)

            elif len(legs) == 2:
                short_leg = next((l for l in legs if str(_leg_field(l, "side", default="")).lower() == "sell"), None)
                long_leg = next((l for l in legs if str(_leg_field(l, "side", default="")).lower() == "buy"), None)

                k_short = _safe_float(_leg_field(short_leg, "strike", "strike_price", default=0.0))
                k_long = _safe_float(_leg_field(long_leg, "strike", "strike_price", default=0.0))
                width = abs(k_short - k_long)

                direction = _infer_vertical_direction(short_leg, long_leg, order_dict, strat_type, k_short, k_long)

                if direction == "credit":
                    # If net credit flow is known, lock max loss (width - price), else lock full width
                    cash_to_lock = round((width - price) * 100.0 * qty, 2) if price > 0.0 else round(width * 100.0 * qty, 2)
                else:
                    cash_to_lock = round(price * 100.0 * qty, 2) if price > 0.0 else round(width * 100.0 * qty, 2)

            # Direct fallback if strike is provided top-level
            if cash_to_lock == 0.0 and shares_to_lock == 0:
                raw_strike = _safe_float(order_dict.get("strike", 0.0))
                if raw_strike > 0.0:
                    cash_to_lock = round(100.0 * raw_strike * qty, 2)

            self.assert_total_cash_risk(cash_to_lock, self.locked_cash)

            # Apply state mutations
            self.locked_cash = round(self.locked_cash + cash_to_lock, 2)
            if shares_to_lock > 0:
                self.locked_shares[sym] = self.locked_shares.get(sym, 0) + shares_to_lock

            lock_id = f"lock-{uuid.uuid4().hex[:12]}"
            lock_type = "shares" if shares_to_lock > 0 else "cash"
            amount_val = float(shares_to_lock) if shares_to_lock > 0 else cash_to_lock

            record = CollateralLockRecord(
                lock_id=lock_id,
                order_id=ref_id,
                order_ref_id=ref_id,
                symbol=sym,
                lock_type=lock_type,
                amount=amount_val,
                cash_locked=cash_to_lock,
                shares_locked=shares_to_lock,
                contracts=qty,
                strike=strike_val,
                strategy_type=strat_type,
                status="locked",
                active=True,
                legs=[l if isinstance(l, dict) else getattr(l, "__dict__", {}) for l in legs],
            )

            self.locks[lock_id] = record
            self.order_to_lock[ref_id] = lock_id
            self.active_positions[ref_id] = {
                "symbol": sym,
                "lock_id": lock_id,
                "strategy_type": strat_type,
                "quantity": qty,
            }

            return True

    def release_collateral_for_fill(self, fill_event: Dict[str, Any]) -> None:
        """
        Releases collateral upon trade fill, cancellation, expiration, or closing fill.
        Thread-safe and idempotent.
        """
        with self._lock:
            order_id = _safe_str(fill_event.get("order_ref_id", fill_event.get("order_id", fill_event.get("lock_id", ""))))

            # Check if this release references a known lock
            lock_id = self.order_to_lock.get(order_id)
            record = self.locks.get(lock_id) if lock_id else None

            if record and record.active:
                # Handle partial or full close
                closed_qty = fill_event.get("closed_quantity")
                total_qty = fill_event.get("total_quantity")

                if closed_qty is not None and total_qty is not None and _safe_int(total_qty) > 0:
                    fraction = min(1.0, float(closed_qty) / float(total_qty))
                    cash_released = round(record.cash_locked * fraction, 2)
                    shares_released = int(round(record.shares_locked * fraction))
                    record.cash_locked = max(0.0, round(record.cash_locked - cash_released, 2))
                    record.shares_locked = max(0, record.shares_locked - shares_released)
                    if record.cash_locked <= 0.0 and record.shares_locked <= 0:
                        record.active = False
                        record.status = "released"
                        self.active_positions.pop(order_id, None)
                else:
                    cash_released = record.cash_locked
                    shares_released = record.shares_locked
                    record.cash_locked = 0.0
                    record.shares_locked = 0
                    record.active = False
                    record.status = "released"
                    self.active_positions.pop(order_id, None)

                record.released_at = datetime.now(timezone.utc).isoformat()
                self.locked_cash = max(0.0, round(self.locked_cash - cash_released, 2))
                if shares_released > 0 and record.symbol in self.locked_shares:
                    self.locked_shares[record.symbol] = max(0, self.locked_shares[record.symbol] - shares_released)

                # Update realized PnL on active release
                if "realized_pnl" in fill_event:
                    pnl = _safe_float(fill_event["realized_pnl"])
                    self.daily_realized_pnl = round(self.daily_realized_pnl + pnl, 2)
                    self.check_circuit_breakers()

            elif record and not record.active:
                # Lock already released: idempotent no-op (do NOT re-add realized PnL)
                pass

            else:
                # If fill event supplies realized_pnl without registered lock
                if "realized_pnl" in fill_event:
                    pnl = _safe_float(fill_event["realized_pnl"])
                    self.daily_realized_pnl = round(self.daily_realized_pnl + pnl, 2)
                    self.check_circuit_breakers()


# ===========================================================================
# 5. Class Alias
# ===========================================================================

# Exact PROJECT.md line 125 naming alignment
RiskGuard = OptionsRiskGuard
