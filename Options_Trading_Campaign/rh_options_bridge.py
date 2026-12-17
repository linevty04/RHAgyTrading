#!/usr/bin/env python3
"""
Autonomous Robinhood MCP Options Bridge & Data Feeds Architecture.
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Provides a unified, resilient brokerage bridge supporting:
1. Dual-Mode Architecture (auto, live, sim) with seamless HTTP 401 failover.
2. High-fidelity Paper Simulation Feed for target underlyings (SOFI, F, PLTR, CLOV, MARA).
3. Live closed-form Black-Scholes Greeks (Delta, Gamma, Theta, Vega, Rho) & IV skew modeling.
4. Level 2 Order Book Depth and Order Flow Imbalance (OFI) calculations.
5. Strict typed dataclasses (OptionChain, OptionContract, OptionQuote, OrderBookSnapshot, OptionOrderPayload).
6. Local atomic caching with TTL enforcement strictly inside Options_Trading_Campaign/data_cache/.
7. 100% read-only isolation on parent workspace c:\\Projects\\Trading.
"""

import os
import sys
import json
import math
import uuid
import time
import queue
import logging
import threading
import subprocess
from datetime import datetime, date, timedelta, timezone
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field

import scipy.stats as stats

# ---------------------------------------------------------------------------
# Isolation & Path Constants
# ---------------------------------------------------------------------------
CURRENT_FILE_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = CURRENT_FILE_DIR
PARENT_ROOT = os.path.dirname(CAMPAIGN_ROOT)

DEFAULT_CACHE_DIR = os.path.join(CAMPAIGN_ROOT, "data_cache")
DEFAULT_LOGS_DIR = os.path.join(CAMPAIGN_ROOT, "logs")
DEFAULT_MCP_SERVER_PATH = os.path.join(PARENT_ROOT, "robinhood_mcp_server.py")
DEFAULT_CREDS_PATH = os.path.join(PARENT_ROOT, "rh_credentials.json")

# Ensure required directories exist inside campaign
os.makedirs(DEFAULT_CACHE_DIR, exist_ok=True)
os.makedirs(DEFAULT_LOGS_DIR, exist_ok=True)
for sub in ["chains", "instruments", "quotes", "fixtures"]:
    os.makedirs(os.path.join(DEFAULT_CACHE_DIR, sub), exist_ok=True)

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
LOG_FILE_PATH = os.path.join(DEFAULT_LOGS_DIR, "mcp_bridge.log")
logger = logging.getLogger("rh_options_bridge")
logger.setLevel(logging.INFO)


def configure_logging() -> None:
    """Attaches file and console handlers on demand (never at module import time)."""
    if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        os.makedirs(DEFAULT_LOGS_DIR, exist_ok=True)
        fh = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        fh.setLevel(logging.INFO)
        formatter = logging.Formatter("[RH-BRIDGE] %(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class BridgeError(RuntimeError):
    """Base exception for Robinhood Options Bridge."""
    pass

class BridgeConnectionError(BridgeError):
    """Raised when MCP server connection fails or times out."""
    pass

class BridgeTimeoutError(BridgeConnectionError, TimeoutError):
    """Raised when an MCP subprocess JSON-RPC call exceeds its deadline."""
    def __init__(self, message: str, *, ref_id: Optional[str] = None, state: str = "unknown") -> None:
        super().__init__(message)
        self.ref_id = ref_id
        self.state = state

class BridgeAuthenticationError(BridgeError):
    """Raised when authentication fails (HTTP 401 token revoked/expired)."""
    pass

class BridgeOrderValidationError(BridgeError, ValueError):
    """Raised when order payload fails pre-trade validation checks."""
    pass

# ---------------------------------------------------------------------------
# Strict Data Contracts (Dataclasses with Dict-Compatibility)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OptionChain:
    """Represents an underlying option chain structure from Robinhood."""
    chain_id: str
    symbol: str
    expiration_dates: List[str]
    trade_value_multiplier: float = 100.0
    underlying_type: str = "equity"
    can_open_position: bool = True
    min_tick_below_cutoff: float = 0.01
    min_tick_above_cutoff: float = 0.05
    cutoff_price: float = 3.00

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "id": self.chain_id,
            "symbol": self.symbol,
            "underlying_symbol": self.symbol,
            "expiration_dates": list(self.expiration_dates),
            "trade_value_multiplier": self.trade_value_multiplier,
            "underlying_type": self.underlying_type,
            "can_open_position": self.can_open_position,
            "min_ticks": {
                "below_tick": self.min_tick_below_cutoff,
                "above_tick": self.min_tick_above_cutoff,
                "cutoff_price": self.cutoff_price
            }
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)

    @classmethod
    def from_rh_dict(cls, data: Dict[str, Any]) -> "OptionChain":
        min_ticks = data.get("min_ticks", {}) or {}
        return cls(
            chain_id=str(data.get("id") or data.get("chain_id")),
            symbol=str(data.get("symbol") or data.get("underlying_symbol")),
            expiration_dates=sorted(list(data.get("expiration_dates", []))),
            trade_value_multiplier=float(data.get("trade_value_multiplier", 100.0)),
            underlying_type=str(data.get("underlying_type", "equity")),
            can_open_position=bool(data.get("can_open_position", True)),
            min_tick_below_cutoff=float(min_ticks.get("below_tick", 0.01)),
            min_tick_above_cutoff=float(min_ticks.get("above_tick", 0.05)),
            cutoff_price=float(min_ticks.get("cutoff_price", 3.00))
        )


@dataclass(frozen=True)
class OptionContract:
    """Represents a specific strike and expiration contract (instrument)."""
    contract_id: str
    chain_id: str
    symbol: str
    strike_price: float
    expiration_date: str  # YYYY-MM-DD
    option_type: str      # 'call' or 'put'
    state: str = "active"
    tradability: str = "tradable"
    issue_date: Optional[str] = None
    url: Optional[str] = None

    def days_to_expiration(self, reference_date: Optional[str] = None) -> int:
        """Computes integer days between reference date (default today UTC) and expiration."""
        if reference_date:
            ref = datetime.strptime(reference_date, "%Y-%m-%d").date()
        else:
            ref = datetime.now(timezone.utc).date()
        exp = datetime.strptime(self.expiration_date, "%Y-%m-%d").date()
        return (exp - ref).days

    def is_wheel_eligible(self, min_strike: float = 5.0, max_strike: float = 12.0) -> bool:
        """Validates if contract falls within Tactical Wheel strike boundaries ($5-$12)."""
        return min_strike <= self.strike_price <= max_strike and self.state == "active" and self.tradability == "tradable"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "id": self.contract_id,
            "chain_id": self.chain_id,
            "symbol": self.symbol,
            "chain_symbol": self.symbol,
            "strike_price": f"{self.strike_price:.4f}",
            "strike": self.strike_price,
            "expiration_date": self.expiration_date,
            "type": self.option_type,
            "option_type": self.option_type,
            "state": self.state,
            "tradability": self.tradability,
            "issue_date": self.issue_date,
            "url": self.url
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)

    @classmethod
    def from_rh_dict(cls, data: Dict[str, Any]) -> "OptionContract":
        return cls(
            contract_id=str(data.get("id") or data.get("contract_id")),
            chain_id=str(data.get("chain_id")),
            symbol=str(data.get("chain_symbol") or data.get("symbol")),
            strike_price=float(data.get("strike_price", 0.0)),
            expiration_date=str(data.get("expiration_date")),
            option_type=str(data.get("type") or data.get("option_type")).lower(),
            state=str(data.get("state", "active")),
            tradability=str(data.get("tradability", "tradable")),
            issue_date=data.get("issue_date"),
            url=data.get("url")
        )


@dataclass(frozen=True)
class OptionQuote:
    """Represents a real-time option quote with market depth and complete Greeks."""
    contract_id: str
    bid: float
    bid_size: int
    ask: float
    ask_size: int
    mark: float
    volume: int
    open_interest: int
    implied_volatility: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    chance_of_profit_long: Optional[float] = None
    chance_of_profit_short: Optional[float] = None
    previous_close_price: Optional[float] = None
    last_trade_price: Optional[float] = None
    updated_at: Optional[str] = None
    greeks_imputed: bool = False
    quote_source: str = "unknown"
    is_synthetic: bool = False
    observed_at: Optional[str] = None

    @property
    def spread(self) -> float:
        return max(0.0, self.ask - self.bid)

    @property
    def spread_bps(self) -> float:
        if self.mark > 0.0:
            return (self.spread / self.mark) * 10000.0
        return 0.0

    def is_liquid(self, max_spread_pct: float = 0.25, min_oi: int = 50) -> bool:
        """Determines if the option has sufficient liquidity for execution."""
        if self.bid <= 0.0 or self.ask <= 0.0 or self.open_interest < min_oi:
            return False
        spread_rel = self.spread / self.mark if self.mark > 0 else 1.0
        return bool(spread_rel <= max_spread_pct)

    def has_valid_greeks(self) -> bool:
        """Verifies Greeks exist and satisfy mathematical domain bounds."""
        vals = [self.delta, self.gamma, self.theta, self.vega, self.rho, self.implied_volatility]
        if any(v is None or math.isnan(v) or math.isinf(v) for v in vals):
            return False
        # Delta bounded [-1.05, 1.05], IV >= 0, Gamma >= -1e-5
        return -1.05 <= self.delta <= 1.05 and self.implied_volatility >= 0.0 and self.gamma >= -1e-5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "instrument_id": self.contract_id,
            "bid": self.bid,
            "bid_price": f"{self.bid:.4f}",
            "bid_size": self.bid_size,
            "ask": self.ask,
            "ask_price": f"{self.ask:.4f}",
            "ask_size": self.ask_size,
            "mark": self.mark,
            "mark_price": f"{self.mark:.4f}",
            "adjusted_mark_price": f"{self.mark:.4f}",
            "spread": self.spread,
            "spread_bps": self.spread_bps,
            "volume": self.volume,
            "open_interest": self.open_interest,
            "implied_volatility": f"{self.implied_volatility:.6f}",
            "iv": self.implied_volatility,
            "delta": f"{self.delta:.6f}",
            "gamma": f"{self.gamma:.6f}",
            "theta": f"{self.theta:.6f}",
            "vega": f"{self.vega:.6f}",
            "rho": f"{self.rho:.6f}",
            "chance_of_profit_long": self.chance_of_profit_long,
            "chance_of_profit_short": self.chance_of_profit_short,
            "previous_close_price": self.previous_close_price,
            "last_trade_price": self.last_trade_price,
            "updated_at": self.updated_at,
            "greeks_imputed": self.greeks_imputed,
            "quote_source": self.quote_source,
            "is_synthetic": self.is_synthetic,
            "observed_at": self.observed_at or self.updated_at
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)

    @classmethod
    def from_rh_dict(cls, data: Dict[str, Any]) -> "OptionQuote":
        if isinstance(data.get("quote"), dict):
            q_dict = dict(data["quote"])
            if isinstance(data.get("close"), dict):
                q_dict.setdefault("previous_close_price", data["close"].get("price"))
            data = q_dict

        def _safe_float(val: Any, default: float = 0.0) -> float:
            if val is None:
                return default
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        def _safe_int(val: Any, default: int = 0) -> int:
            if val is None:
                return default
            try:
                return int(val)
            except (ValueError, TypeError):
                return default

        bid = _safe_float(data.get("bid_price") if "bid_price" in data else data.get("bid", 0.0))
        ask = _safe_float(data.get("ask_price") if "ask_price" in data else data.get("ask", 0.0))
        raw_mark = data.get("mark_price") or data.get("adjusted_mark_price") or data.get("mark")
        mark = _safe_float(raw_mark, (bid + ask) / 2.0 if (bid + ask) > 0 else 0.0)

        return cls(
            contract_id=str(data.get("instrument_id") or data.get("contract_id")),
            bid=bid,
            bid_size=_safe_int(data.get("bid_size")),
            ask=ask,
            ask_size=_safe_int(data.get("ask_size")),
            mark=mark,
            volume=_safe_int(data.get("volume")),
            open_interest=_safe_int(data.get("open_interest")),
            implied_volatility=_safe_float(data.get("implied_volatility") or data.get("iv")),
            delta=_safe_float(data.get("delta")),
            gamma=_safe_float(data.get("gamma")),
            theta=_safe_float(data.get("theta")),
            vega=_safe_float(data.get("vega")),
            rho=_safe_float(data.get("rho")),
            chance_of_profit_long=_safe_float(data.get("chance_of_profit_long")) if data.get("chance_of_profit_long") is not None else None,
            chance_of_profit_short=_safe_float(data.get("chance_of_profit_short")) if data.get("chance_of_profit_short") is not None else None,
            previous_close_price=_safe_float(data.get("previous_close_price")),
            last_trade_price=_safe_float(data.get("last_trade_price")),
            updated_at=data.get("updated_at"),
            greeks_imputed=bool(data.get("greeks_imputed", False)),
            quote_source=str(data.get("quote_source") or "unknown"),
            is_synthetic=bool(data.get("is_synthetic", False)),
            observed_at=data.get("observed_at") or data.get("updated_at")
        )


@dataclass(frozen=True)
class OrderBookSnapshot:
    """Represents a Level 2 order book depth snapshot and OFI metrics."""
    symbol: str
    timestamp: str
    bids: Tuple[Tuple[float, float], ...]  # Tuple of (price, quantity) sorted descending
    asks: Tuple[Tuple[float, float], ...]  # Tuple of (price, quantity) sorted ascending

    @property
    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    @property
    def best_bid_qty(self) -> float:
        return self.bids[0][1] if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    @property
    def best_ask_qty(self) -> float:
        return self.asks[0][1] if self.asks else 0.0

    @property
    def mid_price(self) -> float:
        if self.best_bid > 0.0 and self.best_ask > 0.0:
            return (self.best_bid + self.best_ask) / 2.0
        return max(self.best_bid, self.best_ask)

    @property
    def spread(self) -> float:
        if self.best_ask >= self.best_bid:
            return round(self.best_ask - self.best_bid, 4)
        return 0.0

    def total_bid_depth(self, levels: int = 5) -> float:
        return sum(qty for _, qty in self.bids[:levels])

    def total_ask_depth(self, levels: int = 5) -> float:
        return sum(qty for _, qty in self.asks[:levels])

    def static_ofi(self, levels: int = 5) -> float:
        """
        Static multi-level Order Flow Imbalance ratio:
        OFI = (Total_Bid_Depth - Total_Ask_Depth) / (Total_Bid_Depth + Total_Ask_Depth + 1e-6)
        """
        bid_d = self.total_bid_depth(levels)
        ask_d = self.total_ask_depth(levels)
        total = bid_d + ask_d
        if total <= 0.0:
            return 0.0
        ofi = (bid_d - ask_d) / (total + 1e-6)
        return max(-1.0, min(1.0, ofi))

    def compute_dynamic_ofi(self, prev_snapshot: "OrderBookSnapshot") -> float:
        """
        Computes Cont-Kukanov-Stoikov (2014) discrete OFI between two consecutive snapshots:
        delta_W_b = Q_b(t) if P_b(t) > P_b(t-1) else (Q_b(t) - Q_b(t-1) if P_b(t) == P_b(t-1) else 0)
        delta_W_a = 0 if P_a(t) > P_a(t-1) else (Q_a(t) - Q_a(t-1) if P_a(t) == P_a(t-1) else Q_a(t))
        OFI = delta_W_b - delta_W_a
        Normalized OFI = OFI / (Q_b(t) + Q_a(t) + 1e-6) bounded to [-1.0, 1.0].
        """
        p_b_curr, q_b_curr = self.best_bid, self.best_bid_qty
        p_b_prev, q_b_prev = prev_snapshot.best_bid, prev_snapshot.best_bid_qty

        p_a_curr, q_a_curr = self.best_ask, self.best_ask_qty
        p_a_prev, q_a_prev = prev_snapshot.best_ask, prev_snapshot.best_ask_qty

        # Bid side component
        if p_b_curr > p_b_prev:
            delta_w_b = q_b_curr
        elif p_b_curr == p_b_prev:
            delta_w_b = q_b_curr - q_b_prev
        else:
            delta_w_b = 0.0

        # Ask side component
        if p_a_curr > p_a_prev:
            delta_w_a = 0.0
        elif p_a_curr == p_a_prev:
            delta_w_a = q_a_curr - q_a_prev
        else:
            delta_w_a = q_a_curr

        ofi = delta_w_b - delta_w_a
        denom = q_b_curr + q_a_curr
        if denom <= 0.0:
            return 0.0
        norm_ofi = ofi / (denom + 1e-6)
        return max(-1.0, min(1.0, norm_ofi))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "mid_price": self.mid_price,
            "spread": self.spread,
            "bids": [{"price": p, "quantity": q} for p, q in self.bids],
            "asks": [{"price": p, "quantity": q} for p, q in self.asks],
            "static_ofi": self.static_ofi()
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)

    @classmethod
    def from_rh_dict(cls, data: Dict[str, Any]) -> "OrderBookSnapshot":
        sym = str(data.get("symbol", ""))
        ts = str(data.get("updated_at", datetime.now(timezone.utc).isoformat()))

        raw_bids = data.get("bids", []) or []
        parsed_bids = []
        for b in raw_bids:
            px = float(b.get("price", 0.0))
            qty = float(b.get("quantity", 0.0))
            parsed_bids.append((px, qty))
        parsed_bids.sort(key=lambda x: x[0], reverse=True)

        raw_asks = data.get("asks", []) or []
        parsed_asks = []
        for a in raw_asks:
            px = float(a.get("price", 0.0))
            qty = float(a.get("quantity", 0.0))
            parsed_asks.append((px, qty))
        parsed_asks.sort(key=lambda x: x[0])

        return cls(
            symbol=sym,
            timestamp=ts,
            bids=tuple(parsed_bids),
            asks=tuple(parsed_asks)
        )


@dataclass
class OrderLeg:
    """Represents an individual leg within an option strategy order."""
    option_id: str
    side: str              # 'buy' or 'sell'
    position_effect: str   # 'open' or 'close'
    ratio_quantity: int = 1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforces Robinhood Brokerage MCP order leg integrity rules."""
        if not isinstance(self.option_id, str) or len(self.option_id.strip()) == 0:
            raise BridgeOrderValidationError(f"option_id must be a non-empty string. Got {self.option_id!r}")
        if not isinstance(self.side, str) or self.side.lower() not in ("buy", "sell"):
            raise BridgeOrderValidationError(f"side must be 'buy' or 'sell'. Got {self.side!r}")
        self.side = self.side.lower()
        if not isinstance(self.position_effect, str) or self.position_effect.lower() not in ("open", "close"):
            raise BridgeOrderValidationError(f"position_effect must be 'open' or 'close'. Got {self.position_effect!r}")
        self.position_effect = self.position_effect.lower()
        if not isinstance(self.ratio_quantity, int) or isinstance(self.ratio_quantity, bool) or self.ratio_quantity < 1:
            raise BridgeOrderValidationError(f"ratio_quantity must be an integer >= 1. Got {self.ratio_quantity!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "option_id": self.option_id,
            "instrument_id": self.option_id,
            "side": self.side.lower() if isinstance(self.side, str) else self.side,
            "position_effect": self.position_effect.lower() if isinstance(self.position_effect, str) else self.position_effect,
            "ratio_quantity": int(self.ratio_quantity)
        }

    def to_rh_dict(self) -> Dict[str, Any]:
        return {
            "option_id": self.option_id,
            "side": self.side.lower() if isinstance(self.side, str) else self.side,
            "position_effect": self.position_effect.lower() if isinstance(self.position_effect, str) else self.position_effect,
            "ratio_quantity": int(self.ratio_quantity)
        }

    def __getitem__(self, item: str) -> Any:
        if item == "instrument_id":
            return self.option_id
        if hasattr(self, item):
            return getattr(self, item)
        raise KeyError(item)

    def __setitem__(self, item: str, value: Any) -> None:
        if item == "instrument_id":
            item = "option_id"
        if not hasattr(self, item):
            raise KeyError(item)
        setattr(self, item, value)
        self.validate()

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item) or item == "instrument_id"

    def get(self, item: str, default: Any = None) -> Any:
        if item == "instrument_id":
            return self.option_id
        if hasattr(self, item):
            return getattr(self, item)
        return default


@dataclass
class OptionOrderPayload:
    """Encapsulates exact Robinhood Brokerage MCP options order request."""
    account_number: str
    legs: List[OrderLeg]
    quantity: int
    price: float
    type: str = "limit"
    direction: Optional[str] = None  # 'credit' or 'debit' (required if 2+ legs)
    time_in_force: str = "gfd"
    market_hours: str = "regular_hours"
    ref_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    chain_symbol: Optional[str] = None
    underlying_type: str = "equity"
    stop_price: Optional[float] = None

    def is_single_leg(self) -> bool:
        return len(self.legs) == 1

    def is_multi_leg(self) -> bool:
        return len(self.legs) >= 2

    @property
    def order_type(self) -> str:
        return self.type

    def validate(self) -> None:
        """Enforces Robinhood Brokerage MCP order integrity rules."""
        if not self.account_number or not isinstance(self.account_number, str) or len(self.account_number.strip()) == 0:
            raise BridgeOrderValidationError("account_number is required and must be non-empty.")
        if not self.legs or len(self.legs) > 4:
            raise BridgeOrderValidationError(f"Legs count must be between 1 and 4. Got {len(self.legs) if self.legs else 0}.")
        for i, leg in enumerate(self.legs):
            if not isinstance(leg, OrderLeg):
                raise BridgeOrderValidationError(f"Leg at index {i} must be an OrderLeg instance. Got {type(leg).__name__}.")
            leg.validate()
        if not isinstance(self.quantity, int) or isinstance(self.quantity, bool) or self.quantity < 1:
            raise BridgeOrderValidationError("quantity must be a positive integer >= 1.")
        if not isinstance(self.price, (int, float)) or self.price < 0.0 or math.isnan(self.price) or math.isinf(self.price):
            raise BridgeOrderValidationError("price must be non-negative.")
        if self.type not in ("limit", "market", "stop_limit", "stop_market"):
            raise BridgeOrderValidationError(f"Invalid order type: {self.type}")
        if self.is_multi_leg():
            if self.type != "limit":
                raise BridgeOrderValidationError("Multi-leg orders only support 'limit' type.")
            if not self.direction or not isinstance(self.direction, str) or self.direction.lower() not in ("credit", "debit"):
                raise BridgeOrderValidationError(f"direction ('credit' or 'debit') is required for multi-leg orders. Got {self.direction!r}.")
            self.direction = self.direction.lower()
        else:
            if self.direction is not None:
                if not isinstance(self.direction, str) or self.direction.lower() not in ("credit", "debit"):
                    raise BridgeOrderValidationError(f"Invalid direction: {self.direction!r}. Must be 'credit' or 'debit'.")
                self.direction = self.direction.lower()

    def to_rh_payload(self) -> Dict[str, Any]:
        self.validate()
        payload: Dict[str, Any] = {
            "account_number": self.account_number,
            "legs": [leg.to_rh_dict() for leg in self.legs],
            "quantity": str(self.quantity),
            "type": self.type,
            "time_in_force": self.time_in_force,
            "market_hours": self.market_hours,
            "ref_id": self.ref_id
        }
        if self.type in ("limit", "stop_limit"):
            payload["price"] = f"{self.price:.2f}"
        if self.stop_price is not None and self.type in ("stop_market", "stop_limit"):
            payload["stop_price"] = f"{self.stop_price:.2f}"
        if self.is_multi_leg() and self.direction:
            payload["direction"] = self.direction.lower()
        if self.chain_symbol:
            payload["chain_symbol"] = self.chain_symbol
            payload["underlying_type"] = self.underlying_type
        return payload

    def to_dict(self) -> Dict[str, Any]:
        return {
            "account_number": self.account_number,
            "legs": [leg.to_dict() if hasattr(leg, "to_dict") else leg for leg in self.legs],
            "quantity": self.quantity,
            "price": self.price,
            "type": self.type,
            "direction": self.direction,
            "time_in_force": self.time_in_force,
            "market_hours": self.market_hours,
            "ref_id": self.ref_id,
            "chain_symbol": self.chain_symbol,
            "underlying_type": self.underlying_type,
            "stop_price": self.stop_price
        }

    def __getitem__(self, item: str) -> Any:
        if hasattr(self, item):
            return getattr(self, item)
        raise KeyError(item)

    def __setitem__(self, item: str, value: Any) -> None:
        if not hasattr(self, item):
            raise KeyError(item)
        setattr(self, item, value)

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item)

    def get(self, item: str, default: Any = None) -> Any:
        return getattr(self, item, default)

# ---------------------------------------------------------------------------
# Analytical Black-Scholes Greeks Calculator
# ---------------------------------------------------------------------------
class AnalyticalGreeksCalculator:
    """
    Pure CPU/Scipy closed-form Black-Scholes calculator.
    Provides instant, high-precision pricing and analytical Greeks
    without requiring GPU context initialization during bridge operations.
    """
    RISK_FREE_RATE = 0.045  # 4.5% annual risk-free rate

    @classmethod
    def calculate_skewed_iv(cls, base_iv: float, S: float, K: float, dte: int) -> float:
        """
        Models equity options volatility skew with moneyness smirk and term structure.
        sigma(K, T) = sigma_0 * (1.0 - 0.22*m + 0.12*m^2) * (1.0 + 0.04*sqrt(30/max(dte, 1)))
        Bounded to [0.10, 2.50].
        """
        m = math.log(max(1e-4, K / max(1e-4, S)))
        term_factor = 1.0 + 0.04 * math.sqrt(30.0 / max(1, dte))
        skew_factor = 1.0 - 0.22 * m + 0.12 * (m ** 2)
        skewed_iv = base_iv * skew_factor * term_factor
        return max(0.10, min(2.50, skewed_iv))

    @classmethod
    def calculate_greeks(
        cls,
        S: float,
        K: float,
        T: float,
        sigma: float,
        option_type: str = "call",
        r: float = RISK_FREE_RATE,
        q: float = 0.0
    ) -> Dict[str, float]:
        """
        Calculates price, Delta, Gamma, Theta (per day), Vega (per 1% IV), and Rho (per 1% rate).
        """
        opt_type = option_type.lower()
        if T <= 1e-6:
            # At expiration boundary
            intrinsic = max(0.0, S - K) if opt_type == "call" else max(0.0, K - S)
            delta = 1.0 if (opt_type == "call" and S > K) else (-1.0 if (opt_type == "put" and S < K) else 0.0)
            return {
                "price": intrinsic,
                "delta": delta,
                "gamma": 0.0,
                "theta": 0.0,
                "vega": 0.0,
                "rho": 0.0
            }

        sigma = max(0.01, sigma)
        sqrt_T = math.sqrt(T)
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T

        pdf_d1 = stats.norm.pdf(d1)
        cdf_d1 = stats.norm.cdf(d1)
        cdf_d2 = stats.norm.cdf(d2)
        cdf_neg_d1 = stats.norm.cdf(-d1)
        cdf_neg_d2 = stats.norm.cdf(-d2)

        exp_neg_rT = math.exp(-r * T)
        exp_neg_qT = math.exp(-q * T)

        # Gamma and Vega are identical for Calls and Puts
        gamma = (exp_neg_qT * pdf_d1) / (S * sigma * sqrt_T)
        vega = S * exp_neg_qT * pdf_d1 * sqrt_T * 0.01  # USD per 1% IV change

        if opt_type == "call":
            price = S * exp_neg_qT * cdf_d1 - K * exp_neg_rT * cdf_d2
            delta = exp_neg_qT * cdf_d1
            # Daily decay (/ 365)
            theta_annual = -(S * exp_neg_qT * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * K * exp_neg_rT * cdf_d2 + q * S * exp_neg_qT * cdf_d1
            theta = theta_annual / 365.0
            rho = K * T * exp_neg_rT * cdf_d2 * 0.01  # USD per 1% rate change
        else:
            price = K * exp_neg_rT * cdf_neg_d2 - S * exp_neg_qT * cdf_neg_d1
            delta = exp_neg_qT * (cdf_d1 - 1.0)
            theta_annual = -(S * exp_neg_qT * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * K * exp_neg_rT * cdf_neg_d2 - q * S * exp_neg_qT * cdf_neg_d1
            theta = theta_annual / 365.0
            rho = -K * T * exp_neg_rT * cdf_neg_d2 * 0.01

        return {
            "price": max(0.001, price),
            "delta": delta,
            "gamma": max(0.0, gamma),
            "theta": theta,
            "vega": max(0.0, vega),
            "rho": rho
        }

# ---------------------------------------------------------------------------
# Local Atomic Caching Engine (`data_cache/`)
# ---------------------------------------------------------------------------
class OptionDataCache:
    """
    Manages local filesystem caching with envelope metadata, TTL expiration,
    and atomic file writes inside Options_Trading_Campaign/data_cache/.
    Synchronized via threading.RLock with Windows NTFS retry backoff on atomic rename.
    """
    def __init__(self, cache_dir: str = DEFAULT_CACHE_DIR):
        self.cache_dir = cache_dir
        self._lock = threading.RLock()
        os.makedirs(self.cache_dir, exist_ok=True)
        for cat in ["chains", "instruments", "quotes", "fixtures"]:
            os.makedirs(os.path.join(self.cache_dir, cat), exist_ok=True)

    def _get_path(self, category: str, key: str) -> str:
        safe_key = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in key)
        return os.path.join(self.cache_dir, category, f"{safe_key}.json")

    def get(self, category: str, key: str, source: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            path = self._get_path(category, key)
            if not os.path.exists(path):
                return None
            try:
                with open(path, "r", encoding="utf-8") as f:
                    envelope = json.load(f)
                # Check source filter if provided to prevent cross-mode pollution
                if source is not None and envelope.get("source") != source:
                    logger.debug(f"[CACHE] Source mismatch for {category}/{key}: expected {source}, got {envelope.get('source')}")
                    return None
                # Check TTL
                expires_at = envelope.get("expires_at")
                if expires_at:
                    import re as _re
                    norm_exp = _re.sub(
                        r"\.(\d+)",
                        lambda m: "." + (m.group(1)[:6]).ljust(6, "0"),
                        str(expires_at).strip(),
                    )
                    if norm_exp.endswith(("Z", "z")):
                        norm_exp = norm_exp[:-1] + "+00:00"
                    exp_dt = datetime.fromisoformat(norm_exp)
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                    if datetime.now(timezone.utc) > exp_dt:
                        logger.debug(f"[CACHE] Expired cache for {category}/{key}")
                        return None
                return envelope.get("data")
            except Exception as e:
                logger.warning(f"[CACHE] Error reading {path}: {e}")
                return None

    def set(
        self,
        category: str,
        key: str,
        data: Any,
        ttl_seconds: int = 86400,
        symbol: Optional[str] = None,
        source: str = "sim"
    ) -> None:
        with self._lock:
            path = self._get_path(category, key)
            now_dt = datetime.now(timezone.utc)
            exp_dt = now_dt + timedelta(seconds=ttl_seconds)

            envelope = {
                "cached_at": now_dt.isoformat(),
                "expires_at": exp_dt.isoformat(),
                "ttl_seconds": ttl_seconds,
                "symbol": symbol or key,
                "source": source,
                "data": data
            }

            # Atomic write: write to temp file then atomic rename with retry loop for Windows NTFS locking
            tmp_path = path + f".{uuid.uuid4().hex[:8]}.tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(envelope, f, indent=2)

                max_retries = 5
                base_backoff = 0.010  # 10ms exponential backoff
                for attempt in range(max_retries):
                    try:
                        os.replace(tmp_path, path)
                        break
                    except (PermissionError, OSError) as e:
                        if attempt == max_retries - 1:
                            raise
                        time.sleep(base_backoff * (2 ** attempt))
            except Exception as e:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                logger.error(f"[CACHE] Atomic write failed for {path}: {e}")

# ---------------------------------------------------------------------------
# High-Fidelity Paper Simulation Feed
# ---------------------------------------------------------------------------
NAMESPACE_OPTIONS = uuid.UUID("a3b8e1d0-7a5f-4316-b17e-41b03937c9e1")

class SyntheticMarketFeed:
    """
    Generates deterministic, mathematically calibrated options market data
    for target equities (SOFI, F, PLTR, CLOV, MARA) and generic underlyings.
    Provides realistic option chains, contract UUIDs, Black-Scholes Greeks,
    volatility skew, bid/ask spreads, and Level 2 Order Book depth.
    """
    TARGET_UNIVERSE = {
        "SOFI": {
            "spot": 9.50,
            "base_iv": 0.55,
            "strike_step": 0.50,
            "strike_min": 6.00,
            "strike_max": 14.00,
            "base_vol": 25000,
            "base_oi": 75000,
            "multiplier": 100.0
        },
        "F": {
            "spot": 10.80,
            "base_iv": 0.32,
            "strike_step": 0.50,
            "strike_min": 8.00,
            "strike_max": 15.00,
            "base_vol": 35000,
            "base_oi": 120000,
            "multiplier": 100.0
        },
        "PLTR": {
            "spot": 42.00,
            "base_iv": 0.65,
            "strike_step": 1.00,
            "strike_min": 30.00,
            "strike_max": 55.00,
            "base_vol": 50000,
            "base_oi": 180000,
            "multiplier": 100.0
        },
        "CLOV": {
            "spot": 3.20,
            "base_iv": 0.75,
            "strike_step": 0.50,
            "strike_min": 1.50,
            "strike_max": 6.00,
            "base_vol": 12000,
            "base_oi": 40000,
            "multiplier": 100.0
        },
        "MARA": {
            "spot": 16.50,
            "base_iv": 0.95,
            "strike_step": 0.50,
            "strike_min": 10.00,
            "strike_max": 26.00,
            "base_vol": 45000,
            "base_oi": 150000,
            "multiplier": 100.0
        }
    }

    EXPIRATION_DTES = [7, 14, 21, 30, 45]

    def __init__(self, cache: OptionDataCache):
        self.cache = cache
        self.ref_date = datetime.now(timezone.utc).date()
        # In-memory registry for contract lookup: contract_id -> dict
        self._contract_registry: Dict[str, Dict[str, Any]] = {}
        # Pre-seed universe contracts
        self._seed_universe()

    def _get_ticker_meta(self, symbol: str) -> Dict[str, Any]:
        sym = symbol.upper()
        if sym in self.TARGET_UNIVERSE:
            return self.TARGET_UNIVERSE[sym]
        # Sensible dynamic fallback for generic equities (e.g. SPY, AAPL)
        return {
            "spot": 100.00,
            "base_iv": 0.30,
            "strike_step": 5.00,
            "strike_min": 75.00,
            "strike_max": 125.00,
            "base_vol": 10000,
            "base_oi": 30000,
            "multiplier": 100.0
        }

    def _generate_contract_id(self, symbol: str, expiration: str, opt_type: str, strike: float) -> str:
        seed = f"{symbol.upper()}:{expiration}:{opt_type.lower()}:{strike:.4f}"
        return str(uuid.uuid5(NAMESPACE_OPTIONS, seed))

    def _seed_universe(self) -> None:
        """Pre-seeds all synthetic chains and contracts into registry."""
        for sym in self.TARGET_UNIVERSE:
            self.generate_chain(sym)

    def generate_chain(self, symbol: str) -> OptionChain:
        sym = symbol.upper()
        meta = self._get_ticker_meta(sym)
        chain_id = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{sym}"))

        exp_dates = []
        for dte in self.EXPIRATION_DTES:
            exp_d = self.ref_date + timedelta(days=dte)
            exp_str = exp_d.strftime("%Y-%m-%d")
            exp_dates.append(exp_str)
            # Register contracts for this expiration
            strike = meta["strike_min"]
            while strike <= meta["strike_max"] + 1e-6:
                for opt_type in ("call", "put"):
                    cid = self._generate_contract_id(sym, exp_str, opt_type, strike)
                    self._contract_registry[cid] = {
                        "contract_id": cid,
                        "chain_id": chain_id,
                        "symbol": sym,
                        "strike_price": round(strike, 4),
                        "expiration_date": exp_str,
                        "option_type": opt_type,
                        "dte": dte,
                        "state": "active",
                        "tradability": "tradable"
                    }
                strike += meta["strike_step"]

        exp_dates.sort()
        chain = OptionChain(
            chain_id=chain_id,
            symbol=sym,
            expiration_dates=exp_dates,
            trade_value_multiplier=meta["multiplier"],
            underlying_type="equity",
            can_open_position=True,
            min_tick_below_cutoff=0.01,
            min_tick_above_cutoff=0.05,
            cutoff_price=3.00
        )
        return chain

    def get_contracts(
        self,
        symbol: Optional[str] = None,
        chain_id: Optional[str] = None,
        expiration_date: Optional[str] = None,
        option_type: Optional[str] = None,
        min_strike: Optional[float] = None,
        max_strike: Optional[float] = None,
        state: str = "active"
    ) -> List[OptionContract]:
        results: List[OptionContract] = []
        if symbol:
            sym = symbol.upper()
            if sym not in [c["symbol"] for c in self._contract_registry.values()]:
                self.generate_chain(sym)
            if expiration_date:
                existing_exps = {c["expiration_date"] for c in self._contract_registry.values() if c["symbol"] == sym}
                if expiration_date not in existing_exps:
                    meta = self._get_ticker_meta(sym)
                    chain_id_synth = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{sym}"))
                    strike = meta["strike_min"]
                    while strike <= meta["strike_max"] + 1e-6:
                        for opt_type_gen in ("call", "put"):
                            cid = self._generate_contract_id(sym, expiration_date, opt_type_gen, strike)
                            self._contract_registry[cid] = {
                                "contract_id": cid,
                                "chain_id": chain_id_synth,
                                "symbol": sym,
                                "strike_price": round(strike, 4),
                                "expiration_date": expiration_date,
                                "option_type": opt_type_gen,
                                "dte": 7,
                                "state": "active",
                                "tradability": "tradable"
                            }
                        strike += meta["strike_step"]
        registry_chain_ids = {c["chain_id"] for c in self._contract_registry.values()}
        for c_data in self._contract_registry.values():
            if symbol and c_data["symbol"] != symbol.upper():
                continue
            if chain_id and c_data["chain_id"] != chain_id:
                # If symbol is specified and chain_id is unknown to synthetic registry (e.g. live UUID),
                # do not discard synthetic contracts for the symbol
                if symbol and chain_id not in registry_chain_ids:
                    pass
                else:
                    continue
            if expiration_date and c_data["expiration_date"] != expiration_date:
                continue
            if option_type and c_data["option_type"] != option_type.lower():
                continue
            if min_strike is not None and c_data["strike_price"] < min_strike - 1e-6:
                continue
            if max_strike is not None and c_data["strike_price"] > max_strike + 1e-6:
                continue
            if state and c_data["state"] != state:
                continue

            results.append(OptionContract(
                contract_id=c_data["contract_id"],
                chain_id=c_data["chain_id"],
                symbol=c_data["symbol"],
                strike_price=c_data["strike_price"],
                expiration_date=c_data["expiration_date"],
                option_type=c_data["option_type"],
                state=c_data["state"],
                tradability=c_data["tradability"],
                issue_date="2024-01-15"
            ))
        results.sort(key=lambda x: (x.expiration_date, x.strike_price, x.option_type))
        return results

    def get_quote_for_contract(self, contract_id: str) -> OptionQuote:
        c_data = self._contract_registry.get(contract_id)
        if not c_data:
            # Fallback for unrecognized contract_id (e.g. from unit test mock)
            sym = "SOFI"
            meta = self._get_ticker_meta(sym)
            K = 9.50
            opt_type = "call"
            dte = 30
        else:
            sym = c_data["symbol"]
            meta = self._get_ticker_meta(sym)
            K = c_data["strike_price"]
            opt_type = c_data["option_type"]
            dte = c_data["dte"]

        S = meta["spot"]
        base_iv = meta["base_iv"]
        T = max(1, dte) / 365.0

        # Calculate skewed IV
        iv = AnalyticalGreeksCalculator.calculate_skewed_iv(base_iv, S, K, dte)
        # Calculate closed-form Greeks
        greeks = AnalyticalGreeksCalculator.calculate_greeks(S, K, T, iv, opt_type)

        price = greeks["price"]
        mark = max(0.01, round(price, 2))
        # Spread calculation adhering to tick rule
        half_spread = max(0.01, round(mark * 0.035 + 0.015, 2))
        bid = max(0.01, round(mark - half_spread, 2))
        ask = max(round(bid + 0.01, 2), round(mark + half_spread, 2))
        mark = round((bid + ask) / 2.0, 2)

        # Realistic volume & Open Interest scaled by moneyness
        moneyness_dist = abs(math.log(max(1e-4, K / max(1e-4, S))))
        oi_scale = math.exp(-2.0 * moneyness_dist)
        oi = max(50, int(meta["base_oi"] * oi_scale))
        vol = max(10, int(meta["base_vol"] * oi_scale * 0.15))

        # Probability of profit estimates
        delta = greeks["delta"]
        cop_short = round(1.0 - abs(delta), 4)
        cop_long = round(abs(delta), 4)

        now_iso = datetime.now(timezone.utc).isoformat()
        return OptionQuote(
            contract_id=contract_id,
            bid=bid,
            bid_size=150,
            ask=ask,
            ask_size=200,
            mark=mark,
            volume=vol,
            open_interest=oi,
            implied_volatility=round(iv, 4),
            delta=round(delta, 4),
            gamma=round(greeks["gamma"], 4),
            theta=round(greeks["theta"], 4),
            vega=round(greeks["vega"], 4),
            rho=round(greeks["rho"], 4),
            chance_of_profit_long=cop_long,
            chance_of_profit_short=cop_short,
            previous_close_price=round(mark * 0.98, 2),
            last_trade_price=mark,
            updated_at=now_iso,
            greeks_imputed=False,
            quote_source="synthetic_feed",
            is_synthetic=True,
            observed_at=now_iso
        )

    def get_order_book(self, symbol: str) -> OrderBookSnapshot:
        sym = symbol.upper()
        meta = self._get_ticker_meta(sym)
        S = meta["spot"]

        # Generate 5-level bid/ask depth ladder
        bids = []
        asks = []
        for i in range(1, 6):
            p_bid = round(S - 0.01 * i, 2)
            q_bid = 1000 * (6 - i) + 500
            bids.append((p_bid, float(q_bid)))

            p_ask = round(S + 0.01 * i, 2)
            q_ask = 1000 * (6 - i) + 400
            asks.append((p_ask, float(q_ask)))

        return OrderBookSnapshot(
            symbol=sym,
            timestamp=datetime.now(timezone.utc).isoformat(),
            bids=tuple(bids),
            asks=tuple(asks)
        )

# ---------------------------------------------------------------------------
# Paper Broker & State Engine
# ---------------------------------------------------------------------------
class PaperBroker:
    """
    In-memory simulated brokerage ledger tracking paper cash, collateral locks,
    option and equity positions, and order lifecycle without external disk writes.
    """
    def __init__(self, initial_cash: float = 1000.0, account_number: str = "YOUR_RH_ACCOUNT_ID"):
        self.account_number = account_number
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.collateral_locked = 0.0
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.equity_positions: Dict[str, Dict[str, Any]] = {}
        self.orders: List[Dict[str, Any]] = []

    def reset(self, initial_cash: float = 1000.0) -> None:
        self.cash = initial_cash
        self.collateral_locked = 0.0
        self.positions.clear()
        self.equity_positions.clear()
        self.orders.clear()

    def get_portfolio(self) -> Dict[str, Any]:
        options_market_val = sum(pos.get("market_value", 0.0) for pos in self.positions.values())
        equity_val = sum(pos.get("market_value", 0.0) for pos in self.equity_positions.values())
        total_val = self.cash + self.collateral_locked + options_market_val + equity_val
        buying_power = max(0.0, self.cash)

        return {
            "account_number": self.account_number,
            "total_value": round(total_val, 2),
            "equity_value": round(equity_val, 2),
            "cash": round(self.cash, 2),
            "buying_power": round(buying_power, 2),
            "collateral_locked": round(self.collateral_locked, 2),
            "options_market_value": round(options_market_val, 2)
        }

    def _find_position(self, option_id: str, opposing_side: Optional[str] = None) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Locates an existing position by option_id and optional opposing side for closing."""
        if opposing_side:
            target_side = opposing_side.lower()
            k = f"{option_id}:{target_side}"
            if k in self.positions:
                pos = self.positions[k]
                if pos.get("side", "").lower() == target_side:
                    return k, pos
            if option_id in self.positions:
                pos = self.positions[option_id]
                if pos.get("side", "").lower() == target_side:
                    return option_id, pos
            for k, pos in list(self.positions.items()):
                if pos.get("option_id") == option_id and pos.get("side", "").lower() == target_side:
                    return k, pos
            return None, None

        if option_id in self.positions:
            return option_id, self.positions[option_id]
        for k, pos in list(self.positions.items()):
            if pos.get("option_id") == option_id:
                return k, pos
        return None, None

    def review_order(self, payload: OptionOrderPayload, feed: SyntheticMarketFeed) -> Dict[str, Any]:
        payload.validate()
        quantity = payload.quantity
        limit_price = payload.price

        # Calculate required collateral or premium debit
        collateral_req = 0.0
        est_premium = 0.0
        direction_val = str(payload.direction).lower() if payload.direction else None
        direction = direction_val or ("credit" if any(str(leg.side).lower() == "sell" for leg in payload.legs) else "debit")
        direction = str(direction).lower()
        order_checks = []

        releasable_collateral = 0.0
        for leg in payload.legs:
            leg_side = str(leg.side).lower()
            leg_effect = str(leg.position_effect).lower()
            c_data = feed._contract_registry.get(leg.option_id) if feed else None
            strike = c_data["strike_price"] if c_data else 10.0
            opt_type = str(c_data["option_type"] if c_data else "put").lower()

            if leg_effect == "close":
                opposing_side = "sell" if leg_side == "buy" else "buy"
                _, existing_pos = self._find_position(leg.option_id, opposing_side)
                if not existing_pos:
                    raise BridgeOrderValidationError(
                        f"Cannot close position: no matching opposing {opposing_side} position found for {leg.option_id}."
                    )
                needed_qty = quantity * leg.ratio_quantity
                if existing_pos.get("quantity", 0) < needed_qty:
                    order_checks.append({
                        "type": "invalid_position_effect",
                        "severity": "error",
                        "message": f"Cannot close {needed_qty} contracts for {leg.option_id}; only {existing_pos.get('quantity', 0)} open."
                    })
                if leg_side == "buy" and str(existing_pos.get("side", "")).lower() == "sell":
                    pos_strike = existing_pos.get("strike_price") or strike
                    pos_type = str(existing_pos.get("option_type") or opt_type).lower()
                    if pos_type == "put":
                        releasable_collateral += 100.0 * pos_strike * needed_qty
            elif leg_side == "sell" and leg_effect == "open":
                if opt_type == "put":
                    # Cash-Secured Put: 100 * Strike per contract
                    collateral_req += 100.0 * strike * quantity * leg.ratio_quantity
                    order_checks.append({
                        "type": "buying_power",
                        "severity": "info",
                        "message": f"Cash collateral of ${collateral_req:.2f} required for CSP."
                    })
                elif opt_type == "call":
                    # Covered Call: Requires 100 shares of underlying
                    order_checks.append({
                        "type": "shares_held",
                        "severity": "info",
                        "message": "Covered Call requires 100 shares underlying collateral."
                    })

        est_premium = round(limit_price * 100.0 * quantity, 2)
        can_place = True if not any(c.get("severity") == "error" for c in order_checks) else False

        if direction == "credit":
            if self.cash < collateral_req:
                can_place = False
                order_checks.append({
                    "type": "insufficient_buying_power",
                    "severity": "error",
                    "message": f"Insufficient cash for collateral. Required: ${collateral_req:.2f}, Available: ${self.cash:.2f}"
                })
        else:
            effective_cash = self.cash + releasable_collateral
            if effective_cash < est_premium:
                can_place = False
                order_checks.append({
                    "type": "insufficient_buying_power",
                    "severity": "error",
                    "message": f"Insufficient cash for premium. Required: ${est_premium:.2f}, Available: ${effective_cash:.2f}"
                })

        return {
            "allowed": can_place,
            "can_place": can_place,
            "account_number": self.account_number,
            "quantity": str(quantity),
            "direction": direction,
            "estimated_premium": est_premium,
            "collateral_required": collateral_req,
            "required_collateral": f"{collateral_req:.2f}",
            "regulatory_fees": 0.03,
            "order_checks": order_checks
        }

    def place_order(self, payload: OptionOrderPayload, feed: SyntheticMarketFeed) -> Dict[str, Any]:
        review = self.review_order(payload, feed)
        if not review["allowed"]:
            raise BridgeOrderValidationError(f"Order rejected by risk checks: {review['order_checks']}")

        order_id = str(uuid.uuid4())
        collateral_req = review["collateral_required"]
        est_premium = review["estimated_premium"]
        direction = str(review["direction"]).lower()

        if direction == "credit":
            self.cash -= collateral_req
            self.collateral_locked += collateral_req
            self.cash += est_premium  # Net cash flow received
        else:
            self.cash -= est_premium

        # Record / update positions and release collateral on close
        for leg in payload.legs:
            leg_side = str(leg.side).lower()
            leg_effect = str(leg.position_effect).lower()
            leg_qty = payload.quantity * leg.ratio_quantity
            c_data = feed._contract_registry.get(leg.option_id) if feed else None

            if leg_effect == "close":
                opposing_side = "sell" if leg_side == "buy" else "buy"
                target_key, existing = self._find_position(leg.option_id, opposing_side)
                if not existing:
                    raise BridgeOrderValidationError(
                        f"Cannot close position: no matching opposing {opposing_side} position found for {leg.option_id}."
                    )
                strike = existing.get("strike_price") or (c_data["strike_price"] if c_data else 10.0)
                opt_type = str(existing.get("option_type") or (c_data["option_type"] if c_data else "put")).lower()

                # Release locked collateral if closing short put (side == 'buy', existing side == 'sell')
                if leg_side == "buy" and str(existing.get("side", "")).lower() == "sell":
                    if opt_type == "put":
                        released_collateral = 100.0 * strike * leg_qty
                        released_collateral = min(self.collateral_locked, released_collateral)
                        self.collateral_locked = max(0.0, round(self.collateral_locked - released_collateral, 2))
                        self.cash = round(self.cash + released_collateral, 2)
                    elif opt_type == "call":
                        sym = existing.get("symbol") or (c_data["symbol"] if c_data else payload.chain_symbol)
                        if sym and sym in self.equity_positions:
                            eq = self.equity_positions[sym]
                            eq["shares_locked"] = max(0, eq.get("shares_locked", 0) - 100 * leg_qty)

                # Net out the contract quantity
                existing["quantity"] -= leg_qty
                if existing["quantity"] <= 0:
                    if target_key in self.positions:
                        del self.positions[target_key]
                else:
                    self.positions[target_key] = existing
            else:
                pos_key = f"{leg.option_id}:{leg_side}"
                strike = c_data["strike_price"] if c_data else 10.0
                opt_type = str(c_data["option_type"] if c_data else "put").lower()
                sym = c_data["symbol"] if c_data else (payload.chain_symbol or "")
                existing = self.positions.get(pos_key, {
                    "id": f"pos-{uuid.uuid4().hex[:8]}",
                    "account_number": self.account_number,
                    "option_id": leg.option_id,
                    "symbol": sym,
                    "strike_price": strike,
                    "option_type": opt_type,
                    "quantity": 0,
                    "side": leg_side,
                    "average_open_price": payload.price,
                    "market_value": 0.0
                })
                existing["quantity"] += leg_qty
                self.positions[pos_key] = existing

        order_record = {
            "id": order_id,
            "order_id": order_id,
            "ref_id": payload.ref_id,
            "account_number": self.account_number,
            "state": "filled",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "price": f"{payload.price:.4f}",
            "quantity": str(payload.quantity),
            "direction": direction,
            "legs": [leg.to_rh_dict() for leg in payload.legs],
            "net_cash_flow": est_premium if direction == "credit" else -est_premium,
            "collateral_locked": collateral_req
        }
        self.orders.append(order_record)
        return order_record

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        for o in self.orders:
            if o["id"] == order_id or o.get("order_id") == order_id:
                if o["state"] == "filled":
                    return {"id": order_id, "state": "filled", "success": False, "message": "Cannot cancel filled order"}
                o["state"] = "cancelled"
                return {"id": order_id, "state": "cancelled", "success": True}
        return {"id": order_id, "state": "not_found", "success": False}

# ---------------------------------------------------------------------------
# RobinhoodOptionsBridge (Public Façade)
# ---------------------------------------------------------------------------
class RobinhoodOptionsBridge:
    """
    Autonomous Robinhood MCP Options Bridge with Transparent High-Fidelity
    Simulation Fallback and Microstructure Engine.

    Operational Modes:
    - mode="auto": Probes live MCP; if unauthenticated (HTTP 401) or offline,
                   seamlessly switches to high-fidelity Paper Simulation Feed.
    - mode="sim":  Directly operates in offline deterministic paper mode.
    - mode="live": Requires live Robinhood MCP; raises error on failure.
    """
    def __init__(
        self,
        mode: str = "auto",
        cache_dir: Optional[str] = None,
        mcp_server_path: Optional[str] = None,
        creds_path: Optional[str] = None,
        account_number: str = "YOUR_RH_ACCOUNT_ID",
        live_orders_enabled: bool = False
    ) -> None:
        self.requested_mode = mode.lower()
        self.active_mode = (
            "sim"
            if self.requested_mode in ("sim", "paper")
            else ("live" if self.requested_mode == "live" else "auto")
        )
        self.account_number = account_number
        self.cache_dir = cache_dir or DEFAULT_CACHE_DIR
        self.mcp_server_path = mcp_server_path or DEFAULT_MCP_SERVER_PATH
        self.creds_path = creds_path or DEFAULT_CREDS_PATH

        # Initialize local caching; NEVER create a $1,000 paper book in strict live mode
        self.cache = OptionDataCache(self.cache_dir)
        if self.requested_mode == "live":
            self.feed: Optional[SyntheticMarketFeed] = None
            self.paper_broker: Optional[PaperBroker] = None
        else:
            self.feed = SyntheticMarketFeed(self.cache)
            self.paper_broker = PaperBroker(initial_cash=1000.0, account_number=self.account_number)

        # MCP subprocess state & timed stdout reader
        self.proc: Optional[subprocess.Popen] = None
        self._stdout_queue: Optional["queue.Queue[Optional[str]]"] = None
        self._stdout_queue_proc: Optional[subprocess.Popen] = None
        self._stdout_reader_thread: Optional[threading.Thread] = None
        self._rpc_lock = threading.Lock()
        self.req_id = 0
        self.is_live = False
        self.live_orders_enabled = bool(live_orders_enabled)
        self._snapshot_generation: int = 0
        self.last_positions_snapshot_meta: Optional[Dict[str, Any]] = None

        self._initialize_bridge()

    def _is_strict_live_mode(self) -> bool:
        """Returns True when bridge was constructed or configured for strict live brokerage operation."""
        return (
            getattr(self, "requested_mode", "sim") == "live"
            or getattr(self, "active_mode", "sim") == "live"
            or bool(getattr(self, "live_orders_enabled", False))
        )

    def _initialize_bridge(self) -> None:
        """Initializes connection or transparently transitions to simulation (only in auto/sim mode)."""
        if self.requested_mode in ("sim", "paper"):
            self.active_mode = "sim"
            self.is_live = False
            logger.info("[RH-BRIDGE] Initialized strictly in Paper Simulation Mode.")
            return

        # Attempt to probe live MCP server
        try:
            self._probe_mcp_server()
        except Exception as e:
            if self.requested_mode == "live" or getattr(self, "live_orders_enabled", False) or getattr(self, "active_mode", None) == "live":
                self.is_live = False
                logger.error(f"[RH-BRIDGE] Live mode requested but MCP connection failed: {e}")
                if "401" in str(e) or "Unauthorized" in str(e):
                    raise BridgeAuthenticationError(f"Robinhood OAuth token revoked: {e}")
                raise BridgeConnectionError(f"Failed to connect to Robinhood MCP: {e}")
            else:
                # auto mode: log clear warning and transition gracefully
                logger.warning(
                    f"[RH-BRIDGE] Live Robinhood MCP unavailable ({e}). "
                    "Seamlessly switching to High-Fidelity Paper Simulation Feed."
                )
                self.active_mode = "sim"
                self.is_live = False
                if getattr(self, "feed", None) is None:
                    self.feed = SyntheticMarketFeed(self.cache)
                if getattr(self, "paper_broker", None) is None:
                    self.paper_broker = PaperBroker(initial_cash=1000.0, account_number=self.account_number)

    def _probe_mcp_server(self) -> None:
        """Attempts stdio JSON-RPC handshake with robinhood_mcp_server.py."""
        if not os.path.exists(self.mcp_server_path):
            raise BridgeConnectionError(f"MCP server script not found: {self.mcp_server_path}")

        # Test credentials file
        if os.path.exists(self.creds_path):
            try:
                with open(self.creds_path, "r", encoding="utf-8") as f:
                    creds = json.load(f)
                if not creds.get("refreshToken"):
                    raise BridgeAuthenticationError("Missing refresh token in credentials")
            except Exception as e:
                raise BridgeAuthenticationError(f"Invalid credentials file: {e}")

        # Start subprocess with stderr redirected to Options_Trading_Campaign/logs/
        err_log = open(LOG_FILE_PATH, "a", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-u", self.mcp_server_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_log,
                text=True,
                bufsize=1
            )
            # Send MCP ping or initialize
            init_req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "ping",
                "params": {}
            }
            res = self._send_raw_jsonrpc(init_req, timeout=3.0)
            if "error" in res:
                err_msg = res["error"].get("message", "")
                if "401" in err_msg or "Unauthorized" in err_msg:
                    raise BridgeAuthenticationError(f"HTTP 401 Unauthorized: {err_msg}")
                raise BridgeConnectionError(f"MCP Error: {err_msg}")

            # Now test get_accounts
            probe_tool = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_accounts", "arguments": {}}
            }
            res_tool = self._send_raw_jsonrpc(probe_tool, timeout=4.0)
            if "error" in res_tool:
                err_msg = res_tool["error"].get("message", "")
                if "401" in err_msg or "Unauthorized" in err_msg:
                    raise BridgeAuthenticationError(f"HTTP 401 Unauthorized: {err_msg}")
                raise BridgeConnectionError(f"Tool error: {err_msg}")

            self.is_live = True
            self.active_mode = "live"
            logger.info("[RH-BRIDGE] Successfully connected to Live Robinhood MCP Server.")
        except Exception as ex:
            self.close()
            raise ex
        finally:
            err_log.close()

    def _ensure_stdout_reader(self) -> "queue.Queue[Optional[str]]":
        """Ensures a background daemon thread drains proc.stdout into a timed queue."""
        proc = self.proc
        if proc is None or proc.stdout is None:
            raise BridgeConnectionError("MCP subprocess stdout is unavailable")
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

        t = threading.Thread(target=_reader_loop, name="rh-options-mcp-stdout-reader", daemon=True)
        t.start()
        self._stdout_queue = line_q
        self._stdout_queue_proc = proc
        self._stdout_reader_thread = t
        return line_q

    def _send_raw_jsonrpc(self, payload: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
        if not self.proc or self.proc.poll() is not None:
            raise BridgeConnectionError("MCP subprocess is not active")

        rpc_lock = getattr(self, "_rpc_lock", None)
        if rpc_lock is None:
            rpc_lock = threading.Lock()
            self._rpc_lock = rpc_lock

        with rpc_lock:
            line_q = self._ensure_stdout_reader()
            line = json.dumps(payload) + "\n"
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except Exception as e:
                raise BridgeConnectionError(f"Failed writing to MCP subprocess stdin: {e}") from e

            expected_id = payload.get("id")
            deadline = time.monotonic() + max(0.01, float(timeout))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise BridgeTimeoutError(
                        f"Timeout waiting for JSON-RPC response after {timeout}s",
                        state="unknown",
                    )
                try:
                    resp_line = line_q.get(timeout=remaining)
                except queue.Empty:
                    raise BridgeTimeoutError(
                        f"Timeout waiting for JSON-RPC response after {timeout}s",
                        state="unknown",
                    ) from None
                if resp_line is None:
                    raise BridgeConnectionError("MCP subprocess closed stdout before responding")
                stripped = resp_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    if expected_id is not None and "id" in parsed and parsed.get("id") != expected_id:
                        continue
                    return parsed

    # -----------------------------------------------------------------------
    # Core Brokerage Market Data Feeds
    # -----------------------------------------------------------------------
    def get_chains(self, symbol: str) -> OptionChain:
        """
        Fetches option chains for underlying equity.
        Returns OptionChain dataclass instance.
        """
        sym = symbol.upper()
        mode_tag = "live" if self.is_live else "sim"
        cache_key = f"{mode_tag}_{sym}_chains"

        # Check partitioned cache first with mode validation
        cached = self.cache.get("chains", cache_key, source=mode_tag)
        if cached:
            if self.is_live:
                synth_id = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{sym}"))
                cached_id = str(cached.get("id") or cached.get("chain_id"))
                if cached_id != synth_id:
                    return OptionChain.from_rh_dict(cached)
            else:
                return OptionChain.from_rh_dict(cached)

        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                raise BridgeConnectionError(f"Live get_chains requested for {sym} while bridge is disconnected")
            try:
                self.req_id += 1
                payload = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "get_option_chains", "arguments": {"underlying_symbol": sym}}
                }
                res = self._send_raw_jsonrpc(payload)
                if "result" in res:
                    chains_data = self._extract_result_data(res["result"])
                    chain_list = chains_data.get("chains", [])
                    if chain_list:
                        chain = OptionChain.from_rh_dict(chain_list[0])
                        self.cache.set("chains", cache_key, chain.to_dict(), ttl_seconds=86400, symbol=sym, source="live")
                        return chain
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_option_chains returned empty/error for {sym}: {res.get('error', res)}")
            except Exception as e:
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_chains failed for {sym}: {e}") from e
                logger.warning(f"[RH-BRIDGE] Live get_chains failed ({e}), falling back to sim.")

        # Fallback to high-fidelity synthetic feed (always caches under sim namespace)
        chain = self.feed.generate_chain(sym)
        self.cache.set("chains", f"sim_{sym}_chains", chain.to_dict(), ttl_seconds=86400, symbol=sym, source="sim")
        return chain

    def get_instruments(
        self,
        chain_id: Optional[str] = None,
        symbol: Optional[str] = None,
        expiration_date: Optional[str] = None,
        option_type: Optional[str] = None,
        strike_price: Optional[Union[float, str]] = None,
        min_strike: Optional[float] = None,
        max_strike: Optional[float] = None,
        state: str = "active"
    ) -> List[OptionContract]:
        """
        Lists option contracts (instruments) matching criteria.
        Handles strike corridor filtering and Tactical Wheel selection.
        """
        # Coerce strike_price if provided
        if strike_price is not None:
            strike_val = float(strike_price)
            min_strike = strike_val
            max_strike = strike_val

        # Detect and resolve positional symbol vs chain_id
        chain_obj = None
        if chain_id and not symbol:
            is_uuid = False
            try:
                uuid.UUID(str(chain_id))
                is_uuid = True
            except (ValueError, AttributeError, TypeError):
                is_uuid = False

            if not is_uuid:
                symbol = str(chain_id).strip().upper()
                chain_obj = self.get_chains(symbol)
                chain_id = chain_obj.chain_id
        elif symbol and not chain_id:
            chain_obj = self.get_chains(str(symbol).strip().upper())
            chain_id = chain_obj.chain_id
        elif symbol and not chain_obj:
            chain_obj = self.get_chains(str(symbol).strip().upper())

        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                raise BridgeConnectionError("Live get_instruments requested while bridge is disconnected")
            try:
                self.req_id += 1
                args: Dict[str, Any] = {"state": state}
                if symbol:
                    args["chain_symbol"] = symbol.upper()

                # Verify chain_id is genuine live Robinhood ID (never synthetic simulation UUID)
                is_synthetic = False
                if chain_id:
                    if symbol and str(chain_id) == str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{symbol.upper()}")):
                        is_synthetic = True
                    elif any(str(chain_id) == str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{s}")) for s in ("SOFI", "F", "PLTR", "CLOV", "MARA")):
                        is_synthetic = True
                    elif getattr(self, "feed", None) is not None and any(str(chain_id) == c.get("chain_id") for c in self.feed._contract_registry.values()):
                        is_synthetic = True

                if chain_id and not is_synthetic:
                    args["chain_id"] = str(chain_id)

                if expiration_date:
                    args["expiration_dates"] = expiration_date
                elif chain_obj and getattr(chain_obj, "expiration_dates", None):
                    args["expiration_dates"] = ",".join(chain_obj.expiration_dates[:4])
                if option_type:
                    args["type"] = option_type.lower()
                if strike_price is not None:
                    args["strike_price"] = f"{float(strike_price):.4f}"

                raw_instruments = []
                next_cursor = None
                for _page in range(3):
                    page_args = dict(args)
                    if next_cursor:
                        page_args["cursor"] = next_cursor
                    payload = {
                        "jsonrpc": "2.0",
                        "id": self.req_id,
                        "method": "tools/call",
                        "params": {"name": "get_option_instruments", "arguments": page_args}
                    }
                    res = self._send_raw_jsonrpc(payload)
                    if "result" not in res:
                        if self._is_strict_live_mode():
                            raise BridgeConnectionError(f"Live get_option_instruments error: {res.get('error', res)}")
                        break
                    data = self._extract_result_data(res["result"])
                    raw_instruments.extend(data.get("instruments", []))
                    next_url = str(data.get("next") or "")
                    if "cursor=" in next_url:
                        next_cursor = next_url.split("cursor=")[-1].split("&")[0]
                    elif next_url and not next_url.startswith("http"):
                        next_cursor = next_url
                    else:
                        next_cursor = None
                    if not next_cursor:
                        break
                if raw_instruments:
                    contracts = [OptionContract.from_rh_dict(item) for item in raw_instruments]
                    if min_strike is not None:
                        contracts = [c for c in contracts if c.strike_price >= min_strike - 1e-6]
                    if max_strike is not None:
                        contracts = [c for c in contracts if c.strike_price <= max_strike + 1e-6]
                    return contracts
                if self._is_strict_live_mode():
                    return []
            except Exception as e:
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_instruments failed: {e}") from e
                logger.warning(f"[RH-BRIDGE] Live get_instruments failed ({e}), falling back to sim.")

        # Synthetic paper simulation feed
        # Ensure synthetic feed gets synthetic chain_id if chain_id was a live UUID
        sim_chain_id = chain_id
        if symbol and chain_id and self.feed is not None and chain_id not in [c["chain_id"] for c in self.feed._contract_registry.values()]:
            sim_chain_id = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{symbol.upper()}"))

        return self.feed.get_contracts(
            symbol=symbol,
            chain_id=sim_chain_id,
            expiration_date=expiration_date,
            option_type=option_type,
            min_strike=min_strike,
            max_strike=max_strike,
            state=state
        )

    # Alias get_contracts to get_instruments for API flexibility
    get_contracts = get_instruments

    def get_quotes(self, instrument_ids: List[str]) -> List[OptionQuote]:
        """
        Retrieves real-time/synthetic quotes for option contracts.
        Enforces <= 20 UUIDs chunking constraint per Robinhood MCP specification.
        """
        if not instrument_ids:
            return []

        chunk_size = 20
        all_quotes: List[OptionQuote] = []

        for i in range(0, len(instrument_ids), chunk_size):
            chunk = instrument_ids[i:i + chunk_size]
            quotes_chunk = self._query_quotes_chunk(chunk)
            all_quotes.extend(quotes_chunk)

        return all_quotes

    def _query_quotes_chunk(self, chunk_ids: List[str]) -> List[OptionQuote]:
        """Queries a single batch of <= 20 contract UUIDs."""
        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                raise BridgeConnectionError("Live get_option_quotes requested while bridge is disconnected")
            try:
                self.req_id += 1
                payload = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "get_option_quotes", "arguments": {"instrument_ids": chunk_ids}}
                }
                res = self._send_raw_jsonrpc(payload)
                if "result" in res:
                    data = self._extract_result_data(res["result"])
                    raw_quotes = data.get("results", [])
                    parsed_quotes: List[OptionQuote] = []
                    for item in raw_quotes or []:
                        if not isinstance(item, dict):
                            continue
                        enriched = dict(item)
                        if isinstance(enriched.get("quote"), dict):
                            q_inner = dict(enriched["quote"])
                            q_inner.setdefault("quote_source", "live_broker")
                            q_inner["is_synthetic"] = False
                            q_inner.setdefault("observed_at", q_inner.get("updated_at"))
                            enriched["quote"] = q_inner
                        else:
                            enriched.setdefault("quote_source", "live_broker")
                            enriched["is_synthetic"] = False
                            enriched.setdefault("observed_at", enriched.get("updated_at"))
                        parsed_quotes.append(OptionQuote.from_rh_dict(enriched))
                    return parsed_quotes
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_option_quotes error: {res.get('error', res)}")
            except Exception as e:
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_quotes failed: {e}") from e
                logger.warning(f"[RH-BRIDGE] Live get_quotes failed ({e}), falling back to sim.")

        # Synthetic quotes generation
        return [self.feed.get_quote_for_contract(cid) for cid in chunk_ids]

    def get_order_book(self, symbol: str) -> OrderBookSnapshot:
        """
        Retrieves Level 2 5-tier Order Book depth ladder for equity symbol.
        Used for computing Order Flow Imbalance (OFI) and micro-mid price.
        """
        sym = symbol.upper()
        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                raise BridgeConnectionError(f"Live get_order_book requested for {sym} while bridge is disconnected")
            try:
                self.req_id += 1
                payload = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "get_equity_price_book", "arguments": {"symbols": [sym]}}
                }
                res = self._send_raw_jsonrpc(payload)
                if "result" in res:
                    data = self._extract_result_data(res["result"])
                    books = data.get("books", [])
                    book = next((b for b in books if b.get("symbol") == sym), None)
                    if book:
                        return OrderBookSnapshot.from_rh_dict(book)
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_equity_price_book returned no book for {sym}")
            except Exception as e:
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_order_book failed for {sym}: {e}") from e
                logger.warning(f"[RH-BRIDGE] Live get_order_book failed ({e}), falling back to sim.")

        return self.feed.get_order_book(sym)

    def get_equity_quote(self, symbol: str) -> Dict[str, Any]:
        """
        Returns spot stock quote (bid, ask, last price) with explicit provenance
        ('quote_source', 'is_synthetic', 'observed_at').
        In live/connected mode, NEVER returns synthetic ticker metadata stamped with now.
        """
        sym = symbol.upper()
        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                raise BridgeConnectionError(f"Live equity quote requested for {sym} while bridge is disconnected")
            self.req_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id": self.req_id,
                "method": "tools/call",
                "params": {"name": "get_equity_quotes", "arguments": {"symbols": [sym]}}
            }
            res = self._send_raw_jsonrpc(payload, timeout=10.0)
            if "result" not in res:
                raise BridgeConnectionError(f"Live get_equity_quotes error for {sym}: {res.get('error', res)}")
            data = self._extract_result_data(res["result"])
            raw_results = data.get("results") if isinstance(data, dict) else None
            quote_obj: Optional[Dict[str, Any]] = None
            if isinstance(raw_results, list):
                for entry in raw_results:
                    if not isinstance(entry, dict):
                        continue
                    q_cand = entry.get("quote") if isinstance(entry.get("quote"), dict) else entry
                    if str(q_cand.get("symbol") or "").upper() == sym:
                        quote_obj = q_cand
                        break
            elif isinstance(data, dict) and str(data.get("symbol") or "").upper() == sym:
                quote_obj = data

            if not quote_obj:
                raise BridgeConnectionError(f"Live get_equity_quotes returned no quote for {sym}")

            last_px = quote_obj.get("last_trade_price") or quote_obj.get("last_non_reg_trade_price") or quote_obj.get("spot")
            bid_px = quote_obj.get("bid_price") or quote_obj.get("bid")
            ask_px = quote_obj.get("ask_price") or quote_obj.get("ask")
            try:
                spot_val = float(last_px) if last_px is not None else 0.0
            except (ValueError, TypeError):
                spot_val = 0.0
            if spot_val <= 0.0:
                raise BridgeConnectionError(f"Live get_equity_quotes returned non-positive price for {sym}: {last_px!r}")

            observed_ts = (
                quote_obj.get("updated_at")
                or quote_obj.get("venue_last_trade_time")
                or quote_obj.get("venue_last_non_reg_trade_time")
                or quote_obj.get("observed_at")
            )
            return {
                "symbol": sym,
                "last_trade_price": f"{spot_val:.4f}",
                "bid_price": str(bid_px) if bid_px is not None else None,
                "ask_price": str(ask_px) if ask_px is not None else None,
                "updated_at": observed_ts,
                "observed_at": observed_ts,
                "quote_source": "live_broker",
                "is_synthetic": False
            }

        meta = self.feed._get_ticker_meta(sym)
        spot = meta["spot"]
        now_iso = datetime.now(timezone.utc).isoformat()
        return {
            "symbol": sym,
            "last_trade_price": f"{spot:.4f}",
            "bid_price": f"{spot - 0.01:.4f}",
            "ask_price": f"{spot + 0.01:.4f}",
            "updated_at": now_iso,
            "observed_at": now_iso,
            "quote_source": "synthetic_feed",
            "is_synthetic": True
        }

    # -----------------------------------------------------------------------
    # Account & Portfolio Operations
    # -----------------------------------------------------------------------
    def get_account_info(self) -> Dict[str, Any]:
        """Returns account metadata, agentic_allowed flag, and option level."""
        return {
            "account_number": self.account_number,
            "agentic_allowed": True,
            "option_level": 3,
            "status": "active",
            "mode": self.active_mode
        }

    def get_portfolio(self, account_number: Optional[str] = None) -> Dict[str, Any]:
        """Returns total value, equity, cash, buying power, and locked collateral."""
        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                raise BridgeConnectionError("Live get_portfolio requested while bridge is disconnected")
            try:
                self.req_id += 1
                payload = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "get_portfolio", "arguments": {"account_number": account_number or self.account_number}}
                }
                res = self._send_raw_jsonrpc(payload, timeout=10.0)
                if "result" in res:
                    return self._extract_result_data(res["result"])
                raise BridgeConnectionError(f"Live get_portfolio error: {res.get('error', res)}")
            except Exception as e:
                if self._is_strict_live_mode():
                    raise BridgeConnectionError(f"Live get_portfolio failed: {e}") from e
                logger.warning(f"[RH-BRIDGE] Live get_portfolio failed ({e}), falling back to paper.")
        return self.paper_broker.get_portfolio()

    @staticmethod
    def _extract_next_cursor(data: Dict[str, Any]) -> Optional[str]:
        if not isinstance(data, dict):
            return None
        raw_next = data.get("next_cursor") or data.get("cursor") or data.get("next")
        if not raw_next:
            return None
        s = str(raw_next).strip()
        if not s:
            return None
        if "cursor=" in s:
            return s.split("cursor=")[-1].split("&")[0] or None
        if not s.startswith("http"):
            return s
        return None

    @staticmethod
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

    def get_positions_snapshot(
        self,
        account_number: Optional[str] = None,
        nonzero: bool = True,
        max_pages: int = 100
    ) -> Dict[str, Any]:
        """
        Fetches option positions with explicit provenance, whole-response validation,
        and completeness metadata:
        - authoritative: True ONLY when a complete live broker pagination sequence succeeded
          with explicit list container, zero malformed/null/empty rows, and zero foreign-account rows.
        - complete: True when pagination terminated with no remaining cursor and no validation/RPC errors.
        - source: 'live_broker' | 'paper' | 'error'
        - account_number, observed_at, generation, cross_account_mismatch, reason
        NEVER silently falls back to paper positions in live mode!
        """
        acct = str(account_number or self.account_number).strip()
        gen = int(getattr(self, "_snapshot_generation", 0)) + 1
        self._snapshot_generation = gen
        observed_at = datetime.now(timezone.utc).isoformat()

        def _err_snap(
            *,
            positions_out: List[Dict[str, Any]],
            pages: int,
            error_msg: str,
            reason: str,
            truncated: bool = False,
            cross_account_mismatch: bool = False,
            extra: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            snap_obj: Dict[str, Any] = {
                "positions": positions_out,
                "authoritative": False,
                "complete": False,
                "source": "error",
                "account_number": acct,
                "observed_at": observed_at,
                "generation": gen,
                "pages_fetched": pages,
                "truncated": truncated,
                "cross_account_mismatch": cross_account_mismatch,
                "reason": reason,
                "error": error_msg,
            }
            if extra:
                snap_obj.update(extra)
            self.last_positions_snapshot_meta = dict(snap_obj)
            return snap_obj

        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                return _err_snap(
                    positions_out=[],
                    pages=0,
                    error_msg="Bridge is disconnected in live mode",
                    reason="bridge_disconnected",
                )

            collected: List[Dict[str, Any]] = []
            next_cursor: Optional[str] = None
            pages_fetched = 0
            try:
                for _ in range(max(1, int(max_pages))):
                    self.req_id += 1
                    args: Dict[str, Any] = {"account_number": acct, "nonzero": nonzero}
                    if next_cursor:
                        args["cursor"] = next_cursor
                    mcp_req = {
                        "jsonrpc": "2.0",
                        "id": self.req_id,
                        "method": "tools/call",
                        "params": {"name": "get_option_positions", "arguments": args}
                    }
                    res = self._send_raw_jsonrpc(mcp_req, timeout=10.0)
                    if not isinstance(res, dict) or "result" not in res:
                        err_msg = f"Live get_option_positions RPC error on page {pages_fetched + 1}: {res.get('error', res) if isinstance(res, dict) else res}"
                        return _err_snap(
                            positions_out=collected,
                            pages=pages_fetched,
                            error_msg=err_msg,
                            reason="rpc_error",
                        )

                    data = self._extract_result_data(res["result"])
                    if not isinstance(data, dict):
                        return _err_snap(
                            positions_out=collected,
                            pages=pages_fetched,
                            error_msg="Non-dict payload from get_option_positions",
                            reason="non_dict_payload",
                        )

                    # Validate response-level account scoping if present
                    top_acct_raw = data.get("account_number") if data.get("account_number") is not None else data.get("account")
                    top_acct = self._extract_account_id(top_acct_raw)
                    if top_acct is not None and top_acct != acct:
                        return _err_snap(
                            positions_out=[],
                            pages=pages_fetched,
                            error_msg=f"Response account {top_acct} does not match requested account {acct}",
                            reason="foreign_account_row",
                            cross_account_mismatch=True,
                        )

                    # Require explicit list container ('results' or 'positions'), NEVER empty dict {} or None
                    if "results" in data:
                        raw_rows = data.get("results")
                    elif "positions" in data:
                        raw_rows = data.get("positions")
                    else:
                        raw_rows = None

                    if raw_rows is None or not isinstance(raw_rows, list):
                        return _err_snap(
                            positions_out=collected,
                            pages=pages_fetched,
                            error_msg="Null, missing, or invalid positions list in get_option_positions response",
                            reason="missing_or_invalid_positions_list",
                        )

                    # Validate EVERY row before accepting the page (reject null/empty/malformed/foreign-account rows!)
                    page_valid_rows: List[Dict[str, Any]] = []
                    for idx, p in enumerate(raw_rows):
                        if p is None or not isinstance(p, dict) or len(p) == 0:
                            return _err_snap(
                                positions_out=[],
                                pages=pages_fetched,
                                error_msg=f"Malformed or empty position row at index {idx}: {p!r}",
                                reason="malformed_position_row",
                            )
                        row_acct_raw = p.get("account_number") if p.get("account_number") is not None else p.get("account")
                        row_acct = self._extract_account_id(row_acct_raw)
                        if row_acct is not None and row_acct != acct:
                            return _err_snap(
                                positions_out=[],
                                pages=pages_fetched,
                                error_msg=f"Foreign account position row ({row_acct} != {acct}) at index {idx}",
                                reason="foreign_account_row",
                                cross_account_mismatch=True,
                            )
                        row_id = str(
                            p.get("option_id")
                            or p.get("instrument_id")
                            or p.get("id")
                            or p.get("option")
                            or ""
                        ).strip()
                        raw_qty = p.get("quantity")
                        if not row_id or raw_qty is None or isinstance(raw_qty, bool):
                            return _err_snap(
                                positions_out=[],
                                pages=pages_fetched,
                                error_msg=f"Malformed position row missing contract id or quantity at index {idx}: {p!r}",
                                reason="malformed_position_row",
                            )
                        try:
                            qty_val = float(raw_qty)
                        except (ValueError, TypeError):
                            qty_val = float("nan")
                        if not math.isfinite(qty_val) or qty_val < 0.0:
                            return _err_snap(
                                positions_out=[],
                                pages=pages_fetched,
                                error_msg=f"Malformed position row with invalid quantity {raw_qty!r} at index {idx}",
                                reason="malformed_position_row",
                            )
                        page_valid_rows.append(p)

                    pages_fetched += 1
                    collected.extend(page_valid_rows)
                    next_cursor = self._extract_next_cursor(data)
                    if not next_cursor:
                        break

                if next_cursor:
                    return _err_snap(
                        positions_out=collected,
                        pages=pages_fetched,
                        error_msg=f"Pagination truncated at max_pages={max_pages}",
                        reason="pagination_truncated",
                        truncated=True,
                    )

                filtered = []
                for p in collected:
                    qty_val = float(p.get("quantity"))
                    if nonzero and qty_val <= 0.0:
                        continue
                    filtered.append(p)

                snap = {
                    "positions": filtered,
                    "authoritative": True,
                    "complete": True,
                    "source": "live_broker",
                    "account_number": acct,
                    "observed_at": observed_at,
                    "generation": gen,
                    "pages_fetched": pages_fetched,
                    "truncated": False,
                    "cross_account_mismatch": False,
                    "reason": None,
                    "error": None,
                }
                self.last_positions_snapshot_meta = dict(snap)
                return snap
            except Exception as e:
                logger.error(f"[RH-BRIDGE] Live get_option_positions failed: {e}")
                return _err_snap(
                    positions_out=collected,
                    pages=pages_fetched,
                    error_msg=str(e),
                    reason="timeout" if isinstance(e, BridgeTimeoutError) else "exception",
                    extra={
                        "timeout": isinstance(e, BridgeTimeoutError),
                        "state": "unknown" if isinstance(e, BridgeTimeoutError) else "error",
                    },
                )

        # Explicit Paper / Simulation Mode ONLY
        pos_list = list(self.paper_broker.positions.values()) if self.paper_broker is not None else []
        if nonzero:
            pos_list = [p for p in pos_list if float(p.get("quantity", 0)) > 0.0]
        snap = {
            "positions": pos_list,
            "authoritative": False,
            "complete": True,
            "source": "paper",
            "account_number": acct,
            "observed_at": observed_at,
            "generation": gen,
            "pages_fetched": 1,
            "truncated": False,
            "cross_account_mismatch": False,
            "reason": None,
            "error": None,
        }
        self.last_positions_snapshot_meta = dict(snap)
        return snap

    def get_positions(self, account_number: Optional[str] = None, nonzero: bool = True) -> List[Dict[str, Any]]:
        """
        Returns active open option positions.
        In live mode, raises BridgeConnectionError on error/incomplete pagination instead of
        silently falling back to empty paper positions.
        """
        snap = self.get_positions_snapshot(account_number=account_number, nonzero=nonzero)
        if self.is_live or self._is_strict_live_mode():
            if not (
                snap.get("authoritative") is True
                and snap.get("complete") is True
                and snap.get("source") == "live_broker"
                and not snap.get("cross_account_mismatch")
            ):
                raise BridgeConnectionError(
                    f"Live get_option_positions failed/incomplete: {snap.get('error') or snap.get('reason') or snap.get('source')}"
                )
        return list(snap.get("positions") or [])

    def get_equity_positions(self, account_number: Optional[str] = None, nonzero: bool = True) -> List[Dict[str, Any]]:
        """
        Returns active open EQUITY (stock) positions with share counts and cost basis.
        Used for Covered Call eligibility (100+ uncommitted equity shares), distinct from option positions.
        """
        acct = str(account_number or self.account_number)
        if self.is_live or self._is_strict_live_mode():
            if not self.is_live:
                raise BridgeConnectionError("Live get_equity_positions requested while bridge is disconnected")
            collected: List[Dict[str, Any]] = []
            next_cursor: Optional[str] = None
            for _ in range(100):
                self.req_id += 1
                args: Dict[str, Any] = {"account_number": acct, "nonzero": nonzero}
                if next_cursor:
                    args["cursor"] = next_cursor
                mcp_req = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "get_equity_positions", "arguments": args}
                }
                res = self._send_raw_jsonrpc(mcp_req, timeout=10.0)
                if not isinstance(res, dict) or "result" not in res:
                    raise BridgeConnectionError(f"Live get_equity_positions error: {res.get('error', res) if isinstance(res, dict) else res}")
                data = self._extract_result_data(res["result"])
                raw_rows = data.get("results") if "results" in data else data.get("positions")
                if raw_rows is None or not isinstance(raw_rows, list):
                    raise BridgeConnectionError("Live get_equity_positions returned null/invalid payload")
                collected.extend(raw_rows)
                next_cursor = self._extract_next_cursor(data)
                if not next_cursor:
                    break
            if next_cursor:
                raise BridgeConnectionError("Live get_equity_positions pagination truncated")

            normalized: List[Dict[str, Any]] = []
            for p in collected:
                if not isinstance(p, dict):
                    continue
                qty = float(p.get("quantity") if p.get("quantity") is not None else (p.get("shares") or 0.0))
                if nonzero and qty <= 0.0:
                    continue
                locked = float(
                    p.get("shares_locked")
                    if p.get("shares_locked") is not None
                    else (p.get("shares_held_for_options_collateral") or 0.0)
                )
                cb = float(
                    p.get("average_buy_price")
                    if p.get("average_buy_price") is not None
                    else (p.get("cost_basis") or p.get("average_cost") or 0.0)
                )
                sym = str(p.get("symbol") or "").upper()
                if not sym:
                    continue
                row = dict(p)
                row["symbol"] = sym
                row["shares"] = qty
                row["quantity"] = qty
                row["shares_locked"] = locked
                row["cost_basis"] = cb
                row["asset_type"] = "equity"
                normalized.append(row)
            return normalized

        eq_list = list(self.paper_broker.equity_positions.values()) if self.paper_broker is not None else []
        if nonzero:
            return [
                p for p in eq_list
                if float(p.get("shares") if p.get("shares") is not None else (p.get("quantity") or 0.0)) > 0.0
            ]
        return eq_list

    # -----------------------------------------------------------------------
    # Order Execution & Validation Operations
    # -----------------------------------------------------------------------
    def review_order(self, order_payload: Union[OptionOrderPayload, Dict[str, Any]]) -> Dict[str, Any]:
        """Simulates order validation, buying power, and collateral requirements."""
        payload = self._coerce_payload(order_payload)
        if self._is_strict_live_mode():
            if not (self.is_live and getattr(self, "live_orders_enabled", False)):
                raise BridgeConnectionError("Live review_option_order requested while bridge is disconnected or live orders disabled")
            try:
                self.req_id += 1
                args: Dict[str, Any] = {
                    "account_number": str(payload.account_number or self.account_number),
                    "quantity": str(int(payload.quantity)),
                    "type": str(payload.order_type).lower(),
                    "legs": [
                        {
                            "option_id": str(leg.option_id),
                            "side": str(leg.side).lower(),
                            "position_effect": str(leg.position_effect).lower(),
                            "ratio_quantity": int(leg.ratio_quantity)
                        }
                        for leg in payload.legs
                    ]
                }
                if payload.price is not None and str(payload.order_type).lower() in ("limit", "stop_limit"):
                    args["price"] = f"{float(payload.price):.2f}"
                if payload.time_in_force:
                    args["time_in_force"] = str(payload.time_in_force).lower()
                if payload.direction and len(payload.legs) > 1:
                    args["direction"] = str(payload.direction).lower()
                if payload.chain_symbol:
                    args["chain_symbol"] = str(payload.chain_symbol).upper()
                    args["underlying_type"] = "equity"

                mcp_req = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "review_option_order", "arguments": args}
                }
                res = self._send_raw_jsonrpc(mcp_req, timeout=10.0)
                if "result" in res:
                    return self._extract_result_data(res["result"])
                raise BridgeConnectionError(f"Live review_option_order error: {res.get('error', res)}")
            except Exception as e:
                logger.error(f"[RH-BRIDGE] Live review_option_order failed: {e}")
                raise BridgeConnectionError(f"Live review_option_order failed: {e}") from e
        return self.paper_broker.review_order(payload, self.feed)

    def place_order(self, order_payload: Union[OptionOrderPayload, Dict[str, Any]], timeout: float = 15.0) -> Dict[str, Any]:
        """Submits option order with pre-trade checks and collateral locks."""
        payload = self._coerce_payload(order_payload)
        if self._is_strict_live_mode():
            if not (self.is_live and getattr(self, "live_orders_enabled", False)):
                raise BridgeConnectionError("Live place_option_order requested while bridge is disconnected or live orders disabled")
            try:
                self.req_id += 1
                args: Dict[str, Any] = {
                    "account_number": str(payload.account_number or self.account_number),
                    "quantity": str(int(payload.quantity)),
                    "type": str(payload.order_type).lower(),
                    "legs": [
                        {
                            "option_id": str(leg.option_id),
                            "side": str(leg.side).lower(),
                            "position_effect": str(leg.position_effect).lower(),
                            "ratio_quantity": int(leg.ratio_quantity)
                        }
                        for leg in payload.legs
                    ]
                }
                if payload.price is not None and str(payload.order_type).lower() in ("limit", "stop_limit"):
                    args["price"] = f"{float(payload.price):.2f}"
                if payload.time_in_force:
                    args["time_in_force"] = str(payload.time_in_force).lower()
                if payload.direction and len(payload.legs) > 1:
                    args["direction"] = str(payload.direction).lower()
                if payload.ref_id:
                    args["ref_id"] = str(payload.ref_id)

                mcp_req = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "place_option_order", "arguments": args}
                }
                res = self._send_raw_jsonrpc(mcp_req, timeout=timeout)
                if "result" in res:
                    order_data = self._extract_result_data(res["result"])
                    actual_order = order_data.get("order", order_data) if isinstance(order_data, dict) else {}
                    order_id = actual_order.get("id") or actual_order.get("order_id") or order_data.get("id")
                    logger.info(f"[RH-BRIDGE] Live options order placed successfully: {order_id}")
                    return actual_order if isinstance(actual_order, dict) else order_data
                raise BridgeConnectionError(f"Live place_option_order error: {res.get('error', res)}")
            except BridgeTimeoutError as te:
                logger.error(f"[RH-BRIDGE] Live place_option_order timed out (ref_id={payload.ref_id}): {te}")
                return {
                    "id": None,
                    "order_id": None,
                    "ref_id": payload.ref_id,
                    "state": "unknown",
                    "status": "unknown",
                    "timeout": True,
                    "reconcile_required": True,
                    "error": str(te),
                }
            except Exception as e:
                logger.error(f"[RH-BRIDGE] Live place_option_order failed: {e}")
                raise BridgeConnectionError(f"Live place_option_order failed: {e}") from e
        return self.paper_broker.place_order(payload, self.feed)

    def cancel_order(self, order_id: str, account_number: Optional[str] = None) -> Dict[str, Any]:
        """Cancels resting order."""
        if self._is_strict_live_mode():
            if not (self.is_live and getattr(self, "live_orders_enabled", False)):
                raise BridgeConnectionError("Live cancel_option_order requested while bridge is disconnected or live orders disabled")
            try:
                self.req_id += 1
                args = {"order_id": order_id, "account_number": account_number or self.account_number}
                mcp_req = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "cancel_option_order", "arguments": args}
                }
                res = self._send_raw_jsonrpc(mcp_req, timeout=10.0)
                if "result" in res:
                    return self._extract_result_data(res["result"])
                raise BridgeConnectionError(f"Live cancel_option_order error: {res.get('error', res)}")
            except Exception as e:
                logger.error(f"[RH-BRIDGE] Live cancel_option_order failed: {e}")
                raise BridgeConnectionError(f"Live cancel_option_order failed: {e}") from e
        return self.paper_broker.cancel_order(order_id)

    def get_orders(self, account_number: Optional[str] = None, state: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns order history."""
        if self._is_strict_live_mode():
            if not (self.is_live and getattr(self, "live_orders_enabled", False)):
                raise BridgeConnectionError("Live get_option_orders requested while bridge is disconnected or live orders disabled")
            try:
                self.req_id += 1
                args = {"account_number": account_number or self.account_number}
                if state:
                    args["state"] = state
                mcp_req = {
                    "jsonrpc": "2.0",
                    "id": self.req_id,
                    "method": "tools/call",
                    "params": {"name": "get_option_orders", "arguments": args}
                }
                res = self._send_raw_jsonrpc(mcp_req, timeout=10.0)
                if "result" in res:
                    data = self._extract_result_data(res["result"])
                    return data.get("results", []) or data.get("orders", [])
                raise BridgeConnectionError(f"Live get_option_orders error: {res.get('error', res)}")
            except Exception as e:
                logger.error(f"[RH-BRIDGE] Live get_option_orders failed: {e}")
                raise BridgeConnectionError(f"Live get_option_orders failed: {e}") from e
        orders = self.paper_broker.orders
        if state:
            return [o for o in orders if o.get("state") == state]
        return list(orders)

    def reset_paper_account(self, initial_cash: float = 1000.0) -> None:
        """Resets simulated account cash balance and open positions."""
        if self.paper_broker is not None:
            self.paper_broker.reset(initial_cash)

    def close(self) -> None:
        """Terminates subprocess first (unblocking any reader thread on Windows) and cleans up pipes."""
        proc = self.proc
        self.proc = None
        if proc:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            reader_t = getattr(self, "_stdout_reader_thread", None)
            if reader_t is not None and reader_t.is_alive():
                reader_t.join(timeout=1.0)
            try:
                if proc.stdout and not proc.stdout.closed:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.stderr and not proc.stderr.closed:
                    proc.stderr.close()
            except Exception:
                pass
        self._stdout_queue = None
        self._stdout_queue_proc = None
        self._stdout_reader_thread = None
        self.is_live = False

    # -----------------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------------
    def _coerce_payload(self, raw: Union[OptionOrderPayload, Dict[str, Any]]) -> OptionOrderPayload:
        if isinstance(raw, OptionOrderPayload):
            return raw
        # Convert dict to OptionOrderPayload
        legs_data = raw.get("legs", [])
        legs = []
        for l in legs_data:
            if isinstance(l, OrderLeg):
                legs.append(l)
            else:
                opt_id = l.get("option_id") if l.get("option_id") is not None else l.get("instrument_id")
                legs.append(OrderLeg(
                    option_id=str(opt_id) if opt_id is not None else "",
                    side=str(l.get("side", "")),
                    position_effect=str(l.get("position_effect", "")),
                    ratio_quantity=l.get("ratio_quantity", 1)
                ))
        raw_direction = raw.get("direction")
        direction_norm = raw_direction.lower() if isinstance(raw_direction, str) else raw_direction
        raw_qty = raw.get("quantity", 1)
        if isinstance(raw_qty, str):
            try:
                fq = float(raw_qty)
                if fq.is_integer():
                    raw_qty = int(fq)
            except (ValueError, TypeError):
                pass
        return OptionOrderPayload(
            account_number=str(raw.get("account_number", self.account_number)),
            legs=legs,
            quantity=raw_qty,
            price=float(raw.get("price", 0.0)),
            type=str(raw.get("type", "limit")),
            direction=direction_norm,
            time_in_force=str(raw.get("time_in_force", "gfd")),
            market_hours=str(raw.get("market_hours", "regular_hours")),
            ref_id=str(raw.get("ref_id", str(uuid.uuid4()))),
            chain_symbol=raw.get("chain_symbol"),
            underlying_type=str(raw.get("underlying_type", "equity")),
            stop_price=float(raw.get("stop_price")) if raw.get("stop_price") is not None else None
        )

    def _extract_result_data(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Normalizes MCP multi-envelope responses."""
        if isinstance(result, dict) and result.get("isError"):
            raise BridgeConnectionError(f"MCP tool error: {result}")
        if "structuredContent" in result and "data" in result["structuredContent"]:
            return result["structuredContent"]["data"]
        if "content" in result and isinstance(result["content"], list):
            for item in result["content"]:
                if item.get("type") == "text":
                    try:
                        parsed = json.loads(item.get("text", "{}"))
                        return parsed.get("data", parsed)
                    except Exception:
                        pass
        return result.get("data", result)
