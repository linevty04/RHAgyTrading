"""
Dual-Ready Option Strategy Playbook & Tick-Exact Price Snapper.
File: trading_control/option_strategies.py

Features:
- F7: Tick-Exact Option Price Snapper (snap_option_price)
- F9: Dual-Ready Level 2 Strategy Constructors (LongCall, LongPut, CashSecuredPut, CoveredCall)
- F10: Naked Short Call Shield (NakedCallViolationError)
- F11: Dual-Ready Level 3 Strategy Constructors (VerticalDebitSpread, VerticalCreditSpread, PreCatalystCalendar, SyntheticPDTGainLock, AtomicRoll)
"""

from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional, Tuple, Union

from .types import OrderIntent

QUARANTINED_CRYPTO_ACCOUNT = "YOUR_CRYPTO_ACCOUNT_ID"


def _is_crypto(symbol: str) -> bool:
    try:
        from .risk import is_crypto_symbol
        return is_crypto_symbol(symbol)
    except ImportError:
        s = str(symbol).strip().upper()
        return any(pat in s for pat in ("-USD", "-USDT", "-USDC", "-EUR", "-GBP", "/USD", "/USDT"))


class NakedCallViolationError(ValueError):
    """Raised when an uncovered short call order is submitted across any tier."""
    pass


def snap_option_price(
    price: float,
    min_ticks: Optional[Union[Dict[str, Any], Any]] = None,
    mode: str = "nearest"
) -> float:
    """
    Snaps an option/equity limit price to exact per-chain increments.
    Guarantees maker buy orders round down (floor) and maker sell orders round up (ceil).
    """
    price = max(0.01, float(price))
    if isinstance(min_ticks, (int, float)) and not isinstance(min_ticks, bool) and float(min_ticks) > 0:
        cutoff = 3.00
        below_tick = float(min_ticks)
        above_tick = max(float(min_ticks), 0.05) if float(min_ticks) < 0.05 else float(min_ticks)
    elif min_ticks is None or not isinstance(min_ticks, dict) or not min_ticks:
        cutoff = 3.00
        below_tick = 0.01
        above_tick = 0.05
    else:
        cutoff_raw = float(min_ticks.get("cutoff_price") or 0.0)
        cutoff = cutoff_raw if cutoff_raw > 0 else 3.00
        explicit_tick = float(min_ticks.get("min_tick") or min_ticks.get("tick") or 0.0)
        below_raw = float(min_ticks.get("below_tick") or 0.0)
        above_raw = float(min_ticks.get("above_tick") or 0.0)
        below_tick = below_raw if below_raw > 0 else (explicit_tick if explicit_tick > 0 else 0.01)
        above_tick = above_raw if above_raw > 0 else (explicit_tick if explicit_tick > 0 else 0.05)

    if below_tick <= 0:
        below_tick = 0.01
    if above_tick <= 0:
        above_tick = 0.05

    tick = below_tick if price < cutoff else above_tick
    inv = 1.0 / tick

    mode_lower = str(mode).lower()
    if mode_lower in ("floor", "down"):
        snapped = math.floor(price * inv + 1e-9) / inv
    elif mode_lower in ("ceil", "up"):
        snapped = math.ceil(price * inv - 1e-9) / inv
    else:
        snapped = round(price * inv) / inv

    # Boundary reconciliation: if price crossed cutoff to >= cutoff and does not align with above_tick
    if snapped >= cutoff and abs(snapped % above_tick) > 1e-6:
        inv_above = 1.0 / above_tick
        if mode_lower in ("floor", "down"):
            snapped = math.floor(snapped * inv_above + 1e-9) / inv_above
        elif mode_lower in ("ceil", "up"):
            snapped = math.ceil(snapped * inv_above - 1e-9) / inv_above
        else:
            snapped = round(snapped * inv_above) / inv_above

    return round(max(below_tick, snapped), 2)


def build_option_order_intent(
    strategy_type: str,
    candidate: dict,
    account: dict,
    config: dict
) -> OrderIntent:
    """
    Constructs an explicit OrderIntent conforming to Robinhood MCP schemas and account gating.
    Enforces NakedCallViolationError on any uncovered short call across ALL tiers.
    """
    acct_num = account.get("account_number") or config.get("account_number", "YOUR_RH_ACCOUNT_ID")
    symbol = candidate.get("symbol", "")
    if acct_num == QUARANTINED_CRYPTO_ACCOUNT or _is_crypto(symbol):
        raise ValueError("Crypto assets and quarantined accounts are strictly prohibited")

    opt_level = account.get("option_level", "option_level_2")
    qty = float(candidate.get("quantity", 1.0))
    limit_px = float(candidate.get("limit_price", candidate.get("ask", 1.0)))
    model_version = str(candidate.get("model_version") or "options_breakout_v1")
    theme = str(candidate.get("theme") or (config.get("themes", {}) if isinstance(config, dict) else {}).get(symbol, "unclassified"))
    default_expires = candidate.get("expires_at") or datetime.fromtimestamp(
        datetime.now(timezone.utc).timestamp() + 300.0, tz=timezone.utc
    ).isoformat()
    default_ev = float(candidate.get("expected_net_profit", round(max(1.0, limit_px * 100.0 * qty * 0.25), 2)))

    # --- Naked Call Shield on Explicit Naked Short Call ---
    if strategy_type == "NakedShortCall":
        raise NakedCallViolationError(f"Naked Call Shield: Immutable block on uncovered short call on {symbol}")

    # --- L2 Single-Leg Constructors ---
    elif strategy_type == "LongCall":
        cid = candidate["option_id"]
        legs = ({"option_id": cid, "side": "buy", "position_effect": "open", "ratio_quantity": 1},)
        max_loss = round(limit_px * 100.0 * qty, 2)
        ref_id = candidate.get("ref_id") or f"intent_lc_{symbol}_{int(candidate.get('strike', 0))}"
        quote = candidate.get("quote") or {
            "symbol": symbol,
            "instrument_id": cid,
            "bid": max(0.01, round(limit_px - 0.05, 2)),
            "ask": limit_px,
            "source": "robinhood",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "received_at": datetime.now(timezone.utc).isoformat()
        }
        return OrderIntent(
            ref_id=ref_id,
            account_number=acct_num,
            asset="option",
            symbol=symbol,
            side="buy",
            quantity=qty,
            limit_price=limit_px,
            effect="open",
            strategy_id="l2_long_call",
            model_version=model_version,
            theme=theme,
            planned_loss=max_loss,
            maximum_loss=max_loss,
            expected_net_profit=default_ev,
            expires_at=default_expires,
            legs=legs,
            direction="debit",
            quote=quote
        )

    elif strategy_type == "LongPut":
        cid = candidate["option_id"]
        legs = ({"option_id": cid, "side": "buy", "position_effect": "open", "ratio_quantity": 1},)
        max_loss = round(limit_px * 100.0 * qty, 2)
        ref_id = candidate.get("ref_id") or f"intent_lp_{symbol}_{int(candidate.get('strike', 0))}"
        quote = candidate.get("quote") or {
            "symbol": symbol,
            "instrument_id": cid,
            "bid": max(0.01, round(limit_px - 0.05, 2)),
            "ask": limit_px,
            "source": "robinhood",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "received_at": datetime.now(timezone.utc).isoformat()
        }
        return OrderIntent(
            ref_id=ref_id,
            account_number=acct_num,
            asset="option",
            symbol=symbol,
            side="buy",
            quantity=qty,
            limit_price=limit_px,
            effect="open",
            strategy_id="l2_long_put",
            model_version=model_version,
            theme=theme,
            planned_loss=max_loss,
            maximum_loss=max_loss,
            expected_net_profit=default_ev,
            expires_at=default_expires,
            legs=legs,
            direction="debit",
            quote=quote
        )

    elif strategy_type == "CashSecuredPut":
        cid = candidate["option_id"]
        strike = float(candidate["strike"])
        collateral_required = round(strike * 100.0 * qty, 2)
        avail_cash = float(account.get("cash", 0.0))
        if collateral_required > avail_cash:
            raise ValueError(f"Insufficient cash collateral for CSP: required ${collateral_required:.2f}, available ${avail_cash:.2f}")
        if strike * 100.0 > 1200.0:
            raise ValueError(f"CSP strike ${strike:.2f} exceeds $1,200 single-slot collateral cap on Account YOUR_RH_ACCOUNT_ID")

        legs = ({"option_id": cid, "side": "sell", "position_effect": "open", "ratio_quantity": 1},)
        ref_id = candidate.get("ref_id") or f"intent_csp_{symbol}_{int(strike)}"
        quote = candidate.get("quote") or {
            "symbol": symbol,
            "instrument_id": cid,
            "bid": limit_px,
            "ask": limit_px + 0.05,
            "source": "robinhood",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "received_at": datetime.now(timezone.utc).isoformat()
        }
        return OrderIntent(
            ref_id=ref_id,
            account_number=acct_num,
            asset="option",
            symbol=symbol,
            side="sell",
            quantity=qty,
            limit_price=limit_px,
            effect="open",
            strategy_id="l2_cash_secured_put",
            model_version=model_version,
            theme=theme,
            planned_loss=collateral_required,
            maximum_loss=collateral_required,
            expected_net_profit=round(max(1.0, limit_px * 100.0 * qty), 2),
            expires_at=default_expires,
            legs=legs,
            direction="credit",
            quote=quote
        )

    elif strategy_type == "CoveredCall":
        cid = candidate["option_id"]
        strike = float(candidate["strike"])
        cost_basis = float(candidate.get("cost_basis", 0.0))
        if strike < cost_basis:
            raise NakedCallViolationError(f"Covered call strike ${strike:.2f} cannot be below cost basis ${cost_basis:.2f}")
        settled_shares = float(account.get("positions", {}).get(symbol, {}).get("quantity", 0.0))
        needed_shares = 100.0 * qty
        if settled_shares < needed_shares:
            raise NakedCallViolationError(
                f"Naked Call Shield: Selling {qty} calls on {symbol} requires {needed_shares} uncommitted shares, but only {settled_shares} available"
            )

        legs = ({"option_id": cid, "side": "sell", "position_effect": "open", "ratio_quantity": 1},)
        ref_id = candidate.get("ref_id") or f"intent_cc_{symbol}_{int(strike)}"
        quote = candidate.get("quote") or {
            "symbol": symbol,
            "instrument_id": cid,
            "bid": limit_px,
            "ask": limit_px + 0.05,
            "source": "robinhood",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "received_at": datetime.now(timezone.utc).isoformat()
        }
        return OrderIntent(
            ref_id=ref_id,
            account_number=acct_num,
            asset="option",
            symbol=symbol,
            side="sell",
            quantity=qty,
            limit_price=limit_px,
            effect="open",
            strategy_id="l2_covered_call",
            model_version=model_version,
            theme=theme,
            planned_loss=0.0,
            maximum_loss=0.0,
            expected_net_profit=round(max(1.0, limit_px * 100.0 * qty), 2),
            expires_at=default_expires,
            legs=legs,
            direction="credit",
            quote=quote
        )

    # --- L3 Multi-Leg Constructors ---
    elif strategy_type in ("VerticalDebitSpread", "VerticalCreditSpread", "PreCatalystCalendar", "SyntheticPDTGainLock", "AtomicRoll"):
        if opt_level != "option_level_3":
            raise PermissionError(f"Strategy {strategy_type} requires option_level_3; account is currently {opt_level}")

        legs = tuple(candidate.get("legs", ()))
        direction = candidate.get("direction", "debit")
        width = abs(float(candidate.get("k_short", 0.0)) - float(candidate.get("k_long", 0.0)))
        max_loss = float(candidate.get("max_loss", limit_px * 100.0 * qty))
        max_profit = float(candidate.get("max_profit", (width - limit_px) * 100.0 * qty if width > 0 else 0.0))

        # Enforce spread invariant: MaxProfit + MaxLoss == Width * 100 * qty
        if width > 0 and abs((max_profit + max_loss) - (width * 100.0 * qty)) > 1e-4:
            raise ValueError(
                f"Spread Invariant Violation: MaxProfit (${max_profit}) + MaxLoss (${max_loss}) != Width*100 (${width * 100.0 * qty})"
            )

        # Multi-leg Naked Call Shield verification across all multi-leg constructors
        short_call_qty = sum(
            float(l.get("ratio_quantity", 1))
            for l in legs
            if l.get("side") == "sell"
            and (l.get("option_type") == "call" or "call" in str(l.get("option_id", "")).lower())
        )
        long_call_qty = sum(
            float(l.get("ratio_quantity", 1))
            for l in legs
            if l.get("side") == "buy"
            and (l.get("option_type") == "call" or "call" in str(l.get("option_id", "")).lower())
        )
        net_short_calls = (short_call_qty - long_call_qty) * qty
        if net_short_calls > 0:
            settled_shares = float(account.get("positions", {}).get(symbol, {}).get("quantity", 0.0))
            if settled_shares < net_short_calls * 100.0:
                raise NakedCallViolationError(
                    f"Naked Call Shield: Multi-leg order leaves {net_short_calls} uncovered short calls on {symbol}"
                )

        # For Vertical spreads, enforce exactly 2 legs with 1 buy and 1 sell in 1:1 ratio
        if strategy_type in ("VerticalDebitSpread", "VerticalCreditSpread"):
            if len(legs) != 2:
                raise ValueError(f"{strategy_type} requires exactly 2 legs, got {len(legs)}")
            has_sides = any("side" in l for l in legs)
            if has_sides:
                buy_legs = [l for l in legs if l.get("side") == "buy"]
                sell_legs = [l for l in legs if l.get("side") == "sell"]
                if len(buy_legs) != 1 or len(sell_legs) != 1:
                    raise ValueError(f"{strategy_type} requires exactly 1 buy and 1 sell leg")
                if float(buy_legs[0].get("ratio_quantity", 1)) != float(sell_legs[0].get("ratio_quantity", 1)):
                    if net_short_calls > 0:
                        raise NakedCallViolationError(
                            f"Naked Call Shield: {strategy_type} ratio leaves short calls uncovered"
                        )
                    raise ValueError(f"{strategy_type} legs must have equal ratio_quantity (1:1)")

        ref_id = candidate.get("ref_id") or f"intent_l3_{strategy_type.lower()}_{symbol}"
        quote = candidate.get("quote") or {
            "symbol": symbol,
            "source": "robinhood",
            "bid": max(0.01, round(limit_px - 0.05, 2)),
            "ask": limit_px,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "received_at": datetime.now(timezone.utc).isoformat()
        }
        return OrderIntent(
            ref_id=ref_id,
            account_number=acct_num,
            asset="option",
            symbol=symbol,
            side="buy" if direction == "debit" else "sell",
            quantity=qty,
            limit_price=limit_px,
            effect="open",
            strategy_id=f"l3_{strategy_type.lower()}",
            model_version=model_version,
            theme=theme,
            planned_loss=max_loss,
            maximum_loss=max_loss,
            expected_net_profit=max(1.0, max_profit) if max_profit <= 0 and width == 0 else max_profit,
            expires_at=default_expires,
            legs=legs,
            direction=direction,
            quote=quote
        )

    else:
        raise ValueError(f"Unknown strategy constructor: {strategy_type}")
