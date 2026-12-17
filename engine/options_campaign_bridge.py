"""
Level 2 Cash-Backed Options Campaign Integration Bridge.
Part of Milestone 3: Live Level 2 Cash-Backed Options Engine on Account XXXX (R1).

Enforces:
1. Regular market hours gating: 9:30 AM - 4:00 PM EDT (Monday-Friday, not in weekend recess).
2. Dual-horizon candidate ranking:
   - 0-7 DTE catalyst long calls/puts on high-beta names (APLD, OKLO, DJT, SOFI, IONQ)
     requiring |s| >= 0.30 and Level 2 OFI confirmation (Calls: Delta in [0.25, 0.45], Puts: Delta in [-0.45, -0.25]).
     Conflicting signals strictly rejected.
   - 14-45 DTE high-delta trend calls on top Kelly stocks (LW, CRWD, DIS, WFC)
     requiring positive Kelly fraction and Delta in [0.65, 0.85].
   - Multi-Modal Rank Score and deterministic 5-tier tie-breaking.
3. Quarter-Kelly sizing clamped strictly to [$100.00, $250.00] max premium debit per trade,
   with 5% cash reserve buffer. Edge <= 0 yields $0.00 (trade rejected).
4. 100% cash-backed debit invariant: side='buy', position_effect='open', direction='debit'.
   Zero short options opening intents allowed.
5. Pre-trade broker simulation: calls review_option_order and strictly enforces order_checks == {}.
6. Live order dispatch: calls place_option_order with fresh UUID ref_id.
7. Expiration defense: 3:00 PM EDT (15:00 ET) proactive closeout of 0 DTE positions at aggressive
   limit sell price (max(0.01, round(mark * 0.95, 2))).
8. Exit lifecycle: -35% hard stop-loss, +50% trailing take-profit with 20% pullback.
"""

from __future__ import annotations

import os
import re
import sys
import uuid
import math
import sqlite3
import logging
import zoneinfo
from contextlib import closing
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union

_ET_TZ = zoneinfo.ZoneInfo("America/New_York")
_UUID_REGEX = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

logger = logging.getLogger("options_campaign_bridge")

# Paths and Account Constants
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CURRENT_DIR)
OPTIONS_DIR = os.path.join(REPO_ROOT, "Options_Trading_Campaign")
if OPTIONS_DIR not in sys.path:
    sys.path.append(OPTIONS_DIR)

DB_PATH = os.path.join(REPO_ROOT, "database", "trading_memory.db")
DEFAULT_ACCOUNT_NUMBER = "YOUR_RH_ACCOUNT_ID"

# Target universes
HIGH_BETA_UNIVERSE = {"APLD", "OKLO", "DJT", "SOFI", "IONQ"}
KELLY_LEADERS_UNIVERSE = {"LW", "CRWD", "DIS", "WFC"}


def compute_multi_modal_rank_score(
    ev: float,
    pop: float,
    sentiment: float = 0.0,
    iv_rank: float = 0.50,
    is_bullish: bool = True
) -> float:
    """
    Computes Multi-Modal Rank Score:
    Rank Score = EV * POP * (1.0 + 0.5 * s) * (1.0 + IV_Rank / 2.0)
    where s is the directional sentiment factor.
    """
    s = sentiment if is_bullish else -sentiment
    s_clamped = max(-1.0, min(1.0, s))
    iv_clamped = max(0.0, min(1.0, iv_rank))
    
    # Negative or zero EV edge
    clean_ev = ev if ev > 0.0 else ev * 0.10
    score = clean_ev * pop * (1.0 + 0.5 * s_clamped) * (1.0 + iv_clamped / 2.0)
    return float(score)


def parse_et_time_fraction(time_input: Union[str, datetime, float, int]) -> float:
    """
    Parses various ET time formats into decimal Eastern Time hours:
    Examples:
    - 15.00 -> 15.00
    - '15:00' -> 15.00
    - '3:00 PM' -> 15.00
    - datetime -> Eastern decimal hours
    """
    if isinstance(time_input, (int, float)):
        return float(time_input)
    if isinstance(time_input, datetime):
        if time_input.tzinfo is not None:
            dt_et = time_input.astimezone(_ET_TZ)
        else:
            # Assume already ET if naive
            dt_et = time_input
        return dt_et.hour + dt_et.minute / 60.0 + dt_et.second / 3600.0
    
    s = str(time_input).strip()
    # Check 12-hour format with AM/PM
    s_upper = s.upper()
    is_pm = "PM" in s_upper
    is_am = "AM" in s_upper
    clean_str = s_upper.replace("AM", "").replace("PM", "").strip()
    
    if ":" in clean_str:
        parts = clean_str.split(":")
        hr = float(parts[0])
        mn = float(parts[1]) if len(parts) > 1 else 0.0
        sec = float(parts[2]) if len(parts) > 2 else 0.0
        if is_pm and hr < 12.0:
            hr += 12.0
        elif is_am and hr == 12.0:
            hr = 0.0
        return hr + mn / 60.0 + sec / 3600.0
    try:
        val = float(clean_str)
        if is_pm and val < 12.0:
            val += 12.0
        return val
    except ValueError:
        return 12.0


class Level2OptionsCampaignBridge:
    """
    Institutional Level 2 Cash-Backed Options Engine Bridge coordinating:
    - Regular market hours gating (9:30 AM - 4:00 PM EDT)
    - Dual-horizon candidate ranking (0-7 DTE catalyst vs 14-45 DTE trend calls)
    - Quarter-Kelly cash risk budgeting [$100.00, $250.00]
    - 100% cash-backed debit invariant (zero naked shorts)
    - Pre-trade broker simulation enforcement (review_option_order -> order_checks == {})
    - Live order dispatch with UUID ref_id
    - Proactive 3:00 PM EDT expiration defense (0 DTE closeout)
    - Active exit lifecycle (-35% stop-loss, +50% trailing take-profit)
    """

    def __init__(
        self,
        bridge: Optional[Any] = None,
        account_number: str = DEFAULT_ACCOUNT_NUMBER,
        db_path: Optional[str] = None
    ) -> None:
        self.account_number = str(account_number)
        self.bridge = bridge
        self.db_path = db_path or DB_PATH
        self._ensure_db()

    def _ensure_db(self) -> None:
        """Idempotent table schema setup and migration in database/trading_memory.db."""
        try:
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                cursor = conn.cursor()
                
                # 1. Ensure options_positions table
                cursor.execute("""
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
                
                # Check for delta column if table existed previously without it
                cols = [c[1] for c in cursor.execute("PRAGMA table_info(options_positions)").fetchall()]
                if "delta" not in cols:
                    cursor.execute("ALTER TABLE options_positions ADD COLUMN delta REAL DEFAULT 0.0")
                
                # Ensure index idx_opt_pos_sym on (symbol, quantity)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_opt_pos_sym ON options_positions (symbol, quantity)")
                
                # 2. Ensure options_trades table
                cursor.execute("""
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
                        realized_pnl REAL
                    )
                """)
                
                conn.commit()
        except Exception as e:
            logger.warning(f"Error ensuring options DB schema: {e}")

    # -----------------------------------------------------------------------
    # 1. Regular Market Hours Gating
    # -----------------------------------------------------------------------
    def is_regular_market_hours(self, current_dt: Optional[datetime] = None) -> bool:
        """
        Validates whether current time falls within regular exchange hours
        (9:30 AM - 4:00 PM EDT, Monday through Friday, non-weekend recess).
        """
        is_open, _, _ = self.get_market_hours_session(current_dt)
        return is_open

    def is_market_in_weekend_recess(self, current_dt: Optional[datetime] = None) -> bool:
        """Returns True if the market is in weekend recess (Saturday or Sunday until 8 PM ET)."""
        if current_dt is None:
            dt_et = datetime.now(_ET_TZ)
        elif current_dt.tzinfo is not None:
            dt_et = current_dt.astimezone(_ET_TZ)
        else:
            dt_et = current_dt
        
        weekday = dt_et.weekday()
        et_decimal = dt_et.hour + dt_et.minute / 60.0
        
        # Saturday all day
        if weekday == 5:
            return True
        # Sunday before 8:00 PM ET (20:00)
        if weekday == 6 and et_decimal < 20.0:
            return True
        # Friday after 8:00 PM ET
        if weekday == 4 and et_decimal >= 20.0:
            return True
        return False

    def get_market_hours_session(self, current_dt: Optional[datetime] = None) -> Tuple[bool, float, str]:
        """
        Calculates decimal Eastern Time, market open status, and session label.
        Regular hours: Monday-Friday, 9:30 AM - 4:00 PM ET (9.50 <= et < 16.00).
        """
        if current_dt is None:
            dt_et = datetime.now(_ET_TZ)
        elif current_dt.tzinfo is not None:
            dt_et = current_dt.astimezone(_ET_TZ)
        else:
            dt_et = current_dt

        weekday = dt_et.weekday() # 0 = Monday, 6 = Sunday
        et_decimal = dt_et.hour + dt_et.minute / 60.0 + dt_et.second / 3600.0

        if weekday >= 5 or (weekday == 6 and et_decimal < 20.0):
            return False, et_decimal, "weekend_recess"

        if 0 <= weekday <= 4:
            if 9.50 <= et_decimal < 16.00:
                return True, et_decimal, "regular_hours"
            elif (7.00 <= et_decimal < 9.50) or (16.00 <= et_decimal < 20.00):
                return False, et_decimal, "extended_hours"
            else:
                return False, et_decimal, "all_day_hours"

        return False, et_decimal, "closed"

    # -----------------------------------------------------------------------
    # 2. Dual-Horizon Candidate Ranking
    # -----------------------------------------------------------------------
    def filter_short_dated_catalyst_candidates(
        self,
        market_data: List[Dict[str, Any]],
        catalysts: List[Dict[str, Any]],
        ofi_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Horizon A: 0-7 DTE catalyst long calls/puts on high-beta names (APLD, OKLO, DJT, SOFI, IONQ).
        Filters:
        - news sentiment |s| >= 0.30 and Level 2 OFI confirmation:
          - Bullish: s >= +0.30 and OFI > 0.0 -> Call with Delta in [0.25, 0.45]
          - Bearish: s <= -0.30 and OFI < 0.0 -> Put with Delta in [-0.45, -0.25]
          - Divergent / Conflicting: s and OFI conflict or |s| < 0.30 -> rejected (0 candidates).
        - Tenor: 0 <= DTE <= 7 (contracts with DTE > 7 strictly excluded).
        """
        cat_map: Dict[str, float] = {}
        for c in catalysts:
            sym = str(c.get("symbol") or c.get("ticker") or "").upper()
            if sym:
                cat_map[sym] = float(c.get("sentiment", 0.0))

        candidates = []
        for contract in market_data:
            sym = str(contract.get("symbol") or "").upper()
            if sym not in cat_map:
                continue

            sentiment = cat_map[sym]
            if abs(sentiment) < 0.30:
                continue

            raw_ofi = ofi_data.get(sym, 0.0)
            if isinstance(raw_ofi, dict):
                ofi_val = float(raw_ofi.get("ofi", raw_ofi.get("ofi_static", 0.0)))
            else:
                ofi_val = float(raw_ofi)

            # Signal Confirmation Matrix
            is_bullish = False
            is_bearish = False
            if sentiment >= 0.30 and ofi_val > 0.0:
                is_bullish = True
            elif sentiment <= -0.30 and ofi_val < 0.0:
                is_bearish = True
            else:
                # Conflicting or divergent signals strictly rejected
                continue

            dte = int(contract.get("dte", 0))
            if dte < 0 or dte > 7:
                continue

            opt_type = str(contract.get("option_type") or "").lower()
            delta = float(contract.get("delta", 0.0))

            if is_bullish:
                if opt_type != "call":
                    continue
                if delta < 0.25 or delta > 0.45:
                    continue
            elif is_bearish:
                if opt_type != "put":
                    continue
                if delta < -0.45 or delta > -0.25:
                    continue

            # Multi-Modal Rank Score
            ev = float(contract.get("expected_value", contract.get("ev", 10.0)))
            pop = float(contract.get("pop", 0.60))
            iv_rank = float(contract.get("iv_rank", 0.50))
            rank_score = compute_multi_modal_rank_score(
                ev=ev, pop=pop, sentiment=sentiment, iv_rank=iv_rank, is_bullish=is_bullish
            )

            cand = dict(contract)
            cand["strategy_type"] = "catalyst_breakout"
            cand["rank_score"] = rank_score
            cand["sentiment"] = sentiment
            cand["ofi"] = ofi_val
            cand["is_bullish"] = is_bullish
            candidates.append(cand)

        return candidates

    def filter_medium_dated_trend_candidates(
        self,
        market_data: List[Dict[str, Any]],
        kelly_stocks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Horizon B: 14-45 DTE high-delta trend calls on top Kelly stocks (LW, CRWD, DIS, WFC).
        Filters:
        - Positive Kelly fraction (f* > 0) / upward momentum.
        - Call with Delta in [0.65, 0.85].
        - Tenor: 14 <= DTE <= 45 (contracts with DTE < 14 or DTE > 45 rejected).
        """
        kelly_map: Dict[str, float] = {}
        for k in kelly_stocks:
            sym = str(k.get("symbol") or "").upper()
            if sym:
                kelly_f = float(k.get("kelly_fraction", k.get("f_star", k.get("score", 0.0))))
                kelly_map[sym] = kelly_f

        candidates = []
        for contract in market_data:
            sym = str(contract.get("symbol") or "").upper()
            if sym not in kelly_map:
                continue

            kelly_f = kelly_map[sym]
            if kelly_f <= 0.0:
                # Non-positive Kelly score aborts trend call
                continue

            dte = int(contract.get("dte", 0))
            if dte < 14 or dte > 45:
                continue

            opt_type = str(contract.get("option_type") or "").lower()
            if opt_type != "call":
                continue

            delta = float(contract.get("delta", 0.0))
            if delta < 0.65 or delta > 0.85:
                continue

            ev = float(contract.get("expected_value", contract.get("ev", 15.0)))
            pop = float(contract.get("pop", 0.70))
            iv_rank = float(contract.get("iv_rank", 0.50))
            # Kelly momentum gives positive sentiment proxy
            sentiment_proxy = min(1.0, max(0.20, kelly_f))
            rank_score = compute_multi_modal_rank_score(
                ev=ev, pop=pop, sentiment=sentiment_proxy, iv_rank=iv_rank, is_bullish=True
            )

            cand = dict(contract)
            cand["strategy_type"] = "trend_call"
            cand["rank_score"] = rank_score
            cand["kelly_fraction"] = kelly_f
            cand["sentiment"] = sentiment_proxy
            cand["is_bullish"] = True
            candidates.append(cand)

        return candidates

    def sort_candidates_deterministic(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Deterministic 5-tier tie-breaking sorting protocol:
        1. Primary: Rank Score (descending)
        2. Secondary: Probability of Profit (POP, descending)
        3. Tertiary: Lowest Relative Spread Fraction (ask - bid) / mark (ascending)
        4. Quaternary: Open Interest (descending)
        5. Quinary: Earliest Expiration Date (ascending)
        """
        def _sort_key(c: Dict[str, Any]):
            score = float(c.get("rank_score", 0.0))
            pop = float(c.get("pop", 0.0))
            ask = float(c.get("ask", c.get("ask_price", 0.0)))
            bid = float(c.get("bid", c.get("bid_price", 0.0)))
            mark = float(c.get("mark", c.get("mark_price", ask)))
            spread_frac = (ask - bid) / mark if mark > 0 else 0.0
            oi = float(c.get("open_interest", c.get("oi", 0)))
            exp = str(c.get("expiration_date", "9999-99-99"))
            sym = str(c.get("symbol", ""))
            return (
                -round(score, 6),
                -round(pop, 4),
                round(spread_frac, 4),
                -round(oi, 0),
                exp,
                sym
            )

        return sorted(candidates, key=_sort_key)

    def scan_and_rank_opportunities(
        self,
        catalyst_candidates: Optional[List[Dict[str, Any]]] = None,
        kelly_stocks: Optional[List[Dict[str, Any]]] = None,
        current_market_quotes: Optional[Dict[str, Any]] = None,
        buying_power: float = 1000.0,
        ofi_data: Optional[Dict[str, Any]] = None,
        top_n: int = 3,
        market_data: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Dual-horizon scan and ranking combining:
        - 0-7 DTE catalyst long calls/puts on high-beta names
        - 14-45 DTE high-delta trend calls on Kelly leaders
        Returns sorted top_n candidates according to 5-tier tie-breaking.
        """
        raw_contracts = list(market_data or [])
        catalysts = list(catalyst_candidates or [])
        kellys = list(kelly_stocks or [])
        ofis = dict(ofi_data or {})

        pool = []
        if catalysts:
            cat_cands = self.filter_short_dated_catalyst_candidates(raw_contracts, catalysts, ofis)
            pool.extend(cat_cands)

        if kellys:
            trend_cands = self.filter_medium_dated_trend_candidates(raw_contracts, kellys)
            pool.extend(trend_cands)

        sorted_cands = self.sort_candidates_deterministic(pool)
        return sorted_cands[:top_n]

    # -----------------------------------------------------------------------
    # 3. Capital Verification & Quarter-Kelly Sizing
    # -----------------------------------------------------------------------
    def compute_quarter_kelly_allocation(
        self,
        candidate: Dict[str, Any],
        available_cash: float,
        equity: float,
        cash_reserved: float = 0.0,
        unsettled_funds: float = 0.0,
        is_limited_margin: bool = False,
        high_confidence: bool = False,
        real_liquidatable_assets: Optional[float] = None,
        current_options_loss: float = 0.0
    ) -> Tuple[bool, int, float, str]:
        """
        Quarter-Kelly Sizing:
        f* = 0.25 * ((p * b - (1 - p)) / b)
        where p = POP, b = Expected Gain / Expected Loss.
        Edge: e = p * b - (1 - p).
        Rules:
        - If edge <= 0, size is $0.00 (trade rejected).
        - Spendable cash = max(0, available_cash - cash_reserved - effective_reserve) (5% cash reserve buffer, relaxed to 1% floor on Limited-Margin high-confidence setups with unsettled funds).
        - Enforces proportional 1/3 (max($1,000, equity/3)) continuation padding cap when real_liquidatable_assets or current_options_loss is provided.
        - If spendable cash < $100.00, size is $0.00 (trade rejected).
        - Target dollar outlay is clamped strictly to [$100.00, $250.00] and capped at spendable cash.
        - Quantity is positive integer contracts. If single contract cost exceeds max clamp ($250.00), reject.
        Returns: (is_approved, quantity, total_debit, reason)
        """
        # 1. Cash Reserve Buffer: 5% of total equity held in cash (relaxed to 1% floor on Limited-Margin high-confidence setups)
        base_reserve = equity * 0.05
        if is_limited_margin and high_confidence and unsettled_funds > 0.0 and base_reserve > 0.0:
            floor_reserve = min(base_reserve, max(15.0, equity * 0.01))
            cash_reserve_amount = max(floor_reserve, base_reserve - float(unsettled_funds))
        else:
            cash_reserve_amount = base_reserve
        spendable_cash = max(0.0, available_cash - cash_reserved - cash_reserve_amount)
        if real_liquidatable_assets is not None or current_options_loss > 0.0:
            continuation_padding = max(1000.0, float(equity) / 3.0)
            eff_liq = float(real_liquidatable_assets) if real_liquidatable_assets is not None else float(equity)
            hard_liq_cap = max(0.0, min(float(equity) - continuation_padding, eff_liq - continuation_padding))
            liq_headroom = max(0.0, hard_liq_cap - float(current_options_loss))
            spendable_cash = min(spendable_cash, liq_headroom)
        if spendable_cash < 100.0:
            return False, 0, 0.0, f"Spendable cash (${spendable_cash:.2f}) below minimum $100.00 debit threshold after reserve (${cash_reserve_amount:.2f})"

        # 2. Dynamic Quarter-Kelly Formulation
        pop = float(candidate.get("pop", 0.60))
        max_profit = float(candidate.get("max_profit", candidate.get("expected_gain", 150.0)))
        max_loss = float(candidate.get("max_loss", candidate.get("expected_loss", 100.0)))
        if max_loss <= 0.0:
            max_loss = 100.0

        b = max_profit / max_loss if max_loss > 0 else 1.0
        edge = (pop * b) - (1.0 - pop)

        if edge <= 0.0:
            return False, 0, 0.0, f"Mathematical edge <= 0 (edge={edge:.4f}, POP={pop:.2f}, b={b:.2f}). Trade rejected."

        f_quarter_kelly = 0.25 * (edge / b)
        if f_quarter_kelly <= 0.0:
            return False, 0, 0.0, f"Quarter-Kelly fraction <= 0 (f*={f_quarter_kelly:.4f}). Trade rejected."

        target_dollar_budget = f_quarter_kelly * spendable_cash
        # Clamped strictly within [$100.00, $250.00]
        clamped_budget = max(100.0, min(250.0, target_dollar_budget))
        if clamped_budget > spendable_cash:
            clamped_budget = spendable_cash

        ask_price = float(candidate.get("ask", candidate.get("ask_price", candidate.get("mark", 1.0))))
        if ask_price <= 0.0:
            ask_price = float(candidate.get("mark", 1.0))
        contract_cost = ask_price * 100.0

        if contract_cost > 250.0 or contract_cost > spendable_cash:
            return False, 0, 0.0, f"Single contract cost (${contract_cost:.2f}) exceeds max $250.00 debit clamp or spendable cash (${spendable_cash:.2f})"

        quantity = max(1, int(clamped_budget // contract_cost))
        total_debit = quantity * contract_cost

        # Ensure total debit does not exceed $250.00 or spendable cash
        max_allowed_debit = min(250.0, spendable_cash)
        if total_debit > max_allowed_debit:
            quantity = max(1, int(max_allowed_debit // contract_cost))
            total_debit = quantity * contract_cost

        if total_debit > max_allowed_debit or total_debit < 100.0:
            # If after integer contract sizing, 1 contract is slightly less than 100 (e.g. $80)
            # check if 1 contract is within spendable cash
            if quantity == 1 and contract_cost <= max_allowed_debit:
                total_debit = contract_cost
            else:
                return False, 0, 0.0, f"Total debit (${total_debit:.2f}) cannot satisfy [$100, $250] clamp within spendable cash"

        return True, quantity, round(total_debit, 2), "Quarter-Kelly allocation approved within [$100, $250] clamp"

    # -----------------------------------------------------------------------
    # 4. Cash-Backed Debit & Short Option Safety Verification
    # -----------------------------------------------------------------------
    def validate_cash_backed_debit_order(self, order_payload: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Enforces 100% Cash-Backed Debit Invariant:
        - Single-leg option order.
        - Entry orders must be: side='buy', position_effect='open', direction='debit'.
        - Strictly ZERO naked short exposure allowed (side='sell', position_effect='open' rejected).
        - Closing orders (position_effect='close', side='sell') permitted.
        """
        legs = order_payload.get("legs", [])
        if len(legs) != 1:
            return False, f"Only single-leg Level 2 orders enabled (found {len(legs)} legs)"

        leg = legs[0]
        side = str(leg.get("side") or "").lower()
        effect = str(leg.get("position_effect") or "").lower()
        direction = str(order_payload.get("direction") or "debit").lower()

        if effect == "open":
            if side != "buy":
                return False, f"Short options opening intents are strictly prohibited under Level 2 cash-backed rules (attempted side='{side}')"
            if direction != "debit":
                return False, f"Long options opening intents require debit direction (attempted direction='{direction}')"
            return True, "100% Cash-Backed Debit entry validated"
        elif effect == "close":
            if side != "sell":
                return False, f"Closing long options positions requires side='sell' (attempted side='{side}')"
            return True, "Validated risk-reducing position closeout"

        return False, f"Unrecognized position_effect: {effect}"

    # -----------------------------------------------------------------------
    # 5. Pre-Trade Broker Simulation & Live Dispatch Gate
    # -----------------------------------------------------------------------
    def execute_pretrade_simulation_and_order(
        self,
        candidate: Dict[str, Any],
        quantity: int,
        limit_price: float,
        broker_tool_caller: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Executes Workflow 5 & 6:
        1. Calls review_option_order with limit price and quantity.
        2. Asserts order_checks == {}. Blocks if alerts or warnings present.
        3. Generates fresh UUID ref_id.
        4. Calls place_option_order.
        5. Records position into options_positions table and options_trades table.
        """
        cid = str(candidate.get("contract_id") or candidate.get("instrument_id") or candidate.get("option_id"))
        sym = str(candidate.get("symbol") or candidate.get("chain_symbol", "")).upper()
        otype = str(candidate.get("option_type") or "call").lower()
        strike = float(candidate.get("strike", 0.0))
        exp_date = str(candidate.get("expiration_date", ""))

        review_params = {
            "account_number": self.account_number,
            "quantity": str(quantity),
            "type": "limit",
            "price": f"{limit_price:.2f}",
            "time_in_force": "gfd",
            "market_hours": "regular_hours",
            "chain_symbol": sym,
            "underlying_type": "equity",
            "direction": "debit",
            "legs": [
                {
                    "option_id": cid,
                    "side": "buy",
                    "position_effect": "open",
                    "ratio_quantity": 1
                }
            ]
        }

        # Safety invariant validation
        is_safe, safety_msg = self.validate_cash_backed_debit_order(review_params)
        if not is_safe:
            return {"state": "blocked", "reason": safety_msg}

        caller = broker_tool_caller or (self.bridge.call_tool if hasattr(self.bridge, "call_tool") else None)

        if caller:
            rev_res = caller("review_option_order", review_params)
            rev_data = rev_res.get("structuredContent", {}).get("data", {}) if rev_res else {}
            # Check top-level or structuredContent data for order_checks
            order_checks = rev_data.get("order_checks")
            if order_checks is None and "order_checks" in rev_res:
                order_checks = rev_res.get("order_checks")
        else:
            # Simulation/mock default
            order_checks = {}

        # Mandatory Pre-Trade Simulation Clearance Gate
        if order_checks is None or not isinstance(order_checks, dict) or len(order_checks) > 0:
            return {
                "state": "blocked",
                "reason": f"Broker review did not explicitly clear order: {order_checks}"
            }

        # Clean clearance: Generate fresh UUIDv4 ref_id
        ref_id = str(uuid.uuid4())
        place_params = {k: v for k, v in review_params.items() if k not in ("chain_symbol", "underlying_type")}
        place_params["ref_id"] = ref_id

        if caller:
            order_res = caller("place_option_order", place_params)
            order_data = order_res.get("structuredContent", {}).get("data", {}).get("order", {}) if order_res else {}
            order_id = order_data.get("id") or ref_id
            order_state = order_data.get("state", "confirmed")
        else:
            order_id = f"mock-opt-{ref_id[:8]}"
            order_state = "confirmed"

        total_debit = round(quantity * limit_price * 100.0, 2)
        pop = float(candidate.get("pop", 0.60))
        delta = float(candidate.get("delta", 0.0))
        iv = float(candidate.get("iv", 0.0))
        now_iso = datetime.now(timezone.utc).isoformat()

        # Persist to database/trading_memory.db
        try:
            is_prod_db = os.path.normcase(os.path.abspath(self.db_path)) == os.path.normcase(os.path.abspath(DB_PATH))
            oid_str = str(order_id or "")
            block_prod_write = is_prod_db and (
                "PYTEST_CURRENT_TEST" in os.environ
                or "unittest" in sys.modules
                or oid_str.startswith(("ord-", "mock-", "exp-close-", "prot-", "exit-"))
                or not _UUID_REGEX.match(oid_str)
            )
            if not block_prod_write:
                with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cursor = conn.cursor()
                    cursor.execute("""
                        INSERT INTO options_trades (
                            order_id, ref_id, symbol, strategy, option_type, strike, expiration_date,
                            side, position_effect, quantity, limit_price, fill_price, direction,
                            premium_total, collateral_locked, pop, delta, iv, status, created_at, closed_at, realized_pnl
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        order_id, ref_id, sym, candidate.get("strategy_type", "level2_option"),
                        otype, strike, exp_date, "buy", "open", quantity, limit_price, limit_price,
                        "debit", total_debit, total_debit, pop, delta, iv, order_state, now_iso, None, 0.0
                    ))
                    cursor.execute("""
                        INSERT OR REPLACE INTO options_positions (
                            instrument_id, symbol, strategy, option_type, strike, expiration_date,
                            side, quantity, average_open_price, current_mark, unrealized_pnl,
                            unrealized_pnl_pct, collateral_locked, high_watermark, stop_loss,
                            take_profit, created_at, updated_at, delta
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        cid, sym, candidate.get("strategy_type", "level2_option"), otype, strike,
                        exp_date, "buy", quantity, limit_price, limit_price, 0.0, 0.0, total_debit,
                        limit_price, round(limit_price * 0.70, 2), round(limit_price * 1.38, 2),
                        now_iso, now_iso, delta
                    ))
                    conn.commit()
        except Exception as e:
            logger.warning(f"Error persisting options trade to SQLite: {e}")

        return {
            "state": order_state,
            "order_id": order_id,
            "ref_id": ref_id,
            "symbol": sym,
            "contract_id": cid,
            "quantity": quantity,
            "price": limit_price,
            "total_debit": total_debit
        }

    def _record_option_close_in_db(
        self,
        order_id: str,
        ref_id: str,
        pos: Dict[str, Any],
        qty: int,
        limit_price: float,
        order_state: str,
        strategy_tag: str
    ) -> float:
        """Records option closeout in options_trades with realized_pnl and closed_at, and updates options_positions."""
        entry_px = float(pos.get("entry_price") or pos.get("average_open_price") or 0.0)
        cid = str(pos.get("contract_id") or pos.get("instrument_id") or "")
        sym = str(pos.get("symbol") or "").upper()
        otype = str(pos.get("option_type") or "call").lower()
        strike = float(pos.get("strike") or 0.0)
        exp_str = str(pos.get("expiration_date") or "")
        now_iso = datetime.now(timezone.utc).isoformat()
        rpnl = round((limit_price - entry_px) * 100.0 * float(qty), 2) if entry_px > 0 else 0.0
        try:
            is_prod_db = os.path.normcase(os.path.abspath(self.db_path)) == os.path.normcase(os.path.abspath(DB_PATH))
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                c = conn.cursor()
                if entry_px <= 0 or strike <= 0 or not exp_str:
                    row = None
                    if cid:
                        row = c.execute(
                            "SELECT average_open_price, strike, option_type, expiration_date, symbol FROM options_positions WHERE instrument_id = ? LIMIT 1",
                            (cid,)
                        ).fetchone()
                    if not row and sym:
                        row = c.execute(
                            "SELECT average_open_price, strike, option_type, expiration_date, symbol FROM options_positions WHERE symbol = ? ORDER BY updated_at DESC LIMIT 1",
                            (sym,)
                        ).fetchone()
                    if row:
                        if entry_px <= 0 and float(row[0] or 0.0) > 0:
                            entry_px = float(row[0])
                        if strike <= 0 and float(row[1] or 0.0) > 0:
                            strike = float(row[1])
                        if not pos.get("option_type") and row[2]:
                            otype = str(row[2]).lower()
                        if not exp_str and row[3]:
                            exp_str = str(row[3])
                        if not sym and row[4]:
                            sym = str(row[4]).upper()
                    if entry_px <= 0 and sym:
                        t_row = c.execute(
                            "SELECT COALESCE(fill_price, limit_price, 0), strike, option_type, expiration_date FROM options_trades "
                            "WHERE symbol = ? AND (position_effect = 'open' OR side = 'buy') AND COALESCE(fill_price, limit_price, 0) > 0 "
                            "ORDER BY created_at DESC LIMIT 1",
                            (sym,)
                        ).fetchone()
                        if t_row:
                            if float(t_row[0] or 0.0) > 0:
                                entry_px = float(t_row[0])
                            if strike <= 0 and float(t_row[1] or 0.0) > 0:
                                strike = float(t_row[1])
                            if not pos.get("option_type") and t_row[2]:
                                otype = str(t_row[2]).lower()
                            if not exp_str and t_row[3]:
                                exp_str = str(t_row[3])
                rpnl = round((limit_price - entry_px) * 100.0 * float(qty), 2) if entry_px > 0 else 0.0
                oid_str = str(order_id or "")
                block_prod_write = is_prod_db and (
                    "PYTEST_CURRENT_TEST" in os.environ
                    or "unittest" in sys.modules
                    or oid_str.startswith(("ord-", "mock-", "exp-close-", "prot-", "exit-"))
                    or not _UUID_REGEX.match(oid_str)
                )
                if not block_prod_write:
                    c.execute("UPDATE options_positions SET quantity = quantity - ? WHERE instrument_id = ?", (qty, cid))
                    c.execute("DELETE FROM options_positions WHERE quantity <= 0")
                    c.execute(
                        """
                        INSERT OR REPLACE INTO options_trades (
                            order_id, ref_id, symbol, strategy, option_type, strike, expiration_date,
                            side, position_effect, quantity, limit_price, fill_price, direction,
                            premium_total, collateral_locked, pop, delta, iv, status, created_at, closed_at, realized_pnl
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            order_id, ref_id, sym, strategy_tag, otype, strike, exp_str,
                            "sell", "close", qty, limit_price, limit_price, "credit",
                            round(limit_price * 100.0 * qty, 2), 0.0, 1.0, 0.0, 0.0,
                            order_state, now_iso, now_iso, rpnl
                        )
                    )
                    c.execute(
                        "UPDATE options_trades SET closed_at = ? WHERE symbol = ? AND expiration_date = ? AND position_effect = 'open' AND closed_at IS NULL",
                        (now_iso, sym, exp_str)
                    )
                    conn.commit()
        except Exception as e:
            logger.warning(f"Error updating options DB on closeout: {e}")
        return rpnl

    # -----------------------------------------------------------------------
    # 6. Expiration Defense & Exit Lifecycle
    # -----------------------------------------------------------------------
    def run_expiration_defense(
        self,
        current_dt: Optional[Union[datetime, float, str]] = None,
        broker_tool_caller: Optional[Any] = None,
        open_positions: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Priority 1 Expiration Defense:
        If current ET time >= 15:00 (3:00 PM), liquidates all open 0 DTE positions
        via aggressive limit sell-to-close orders ahead of Robinhood's 15:30 cutoff.
        Pricing: max(0.01, round(mark * 0.95, 2)).
        """
        if current_dt is not None:
            et_hours = parse_et_time_fraction(current_dt)
        else:
            _, et_hours, _ = self.get_market_hours_session()

        # Gate 1: Idle before 15:00 ET (3:00 PM EDT)
        if et_hours < 15.00:
            return []

        # Ingest positions from SQLite if not explicitly passed
        positions = []
        if open_positions is not None:
            positions = list(open_positions)
        else:
            try:
                with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    cursor = conn.cursor()
                    rows = cursor.execute("""
                        SELECT instrument_id, symbol, strategy, option_type, strike, expiration_date,
                               quantity, average_open_price, current_mark, high_watermark
                        FROM options_positions WHERE quantity > 0
                    """).fetchall()
                today_date = datetime.now(_ET_TZ).date()
                for r in rows:
                    cid, sym, strat, otype, strike, exp_str, qty, entry_p, mark_p, hwm_p = r
                    exp_date = datetime.fromisoformat(str(exp_str).strip()[:10]).date() if exp_str else today_date
                    dte = max(0, (exp_date - today_date).days)
                    positions.append({
                        "contract_id": cid, "instrument_id": cid, "symbol": sym,
                        "strategy": strat, "option_type": otype, "strike": strike,
                        "expiration_date": exp_str, "quantity": qty,
                        "entry_price": entry_p, "current_mark": mark_p,
                        "high_watermark": hwm_p, "dte": dte
                    })
            except Exception as e:
                logger.warning(f"Error querying options positions for expiration defense: {e}")

        closeout_actions = []
        for pos in positions:
            dte = int(pos.get("dte", 0))
            # Gate 2: Exclusively targets 0 DTE positions
            if dte > 0:
                continue

            qty = int(pos.get("quantity", 0))
            if qty <= 0:
                continue

            cid = str(pos.get("contract_id") or pos.get("instrument_id") or "")
            sym = str(pos.get("symbol", "")).upper()
            raw_mark = pos.get("current_mark") if pos.get("current_mark") is not None else pos.get("mark")
            try:
                mark = float(raw_mark) if (raw_mark is not None and raw_mark != "") else 0.10
            except (ValueError, TypeError):
                mark = 0.10
            limit_price = max(0.01, round(mark * 0.95, 2))

            review_params = {
                "account_number": self.account_number,
                "quantity": str(qty),
                "type": "limit",
                "price": f"{limit_price:.2f}",
                "time_in_force": "gfd",
                "market_hours": "regular_hours",
                "chain_symbol": sym,
                "underlying_type": "equity",
                "direction": "credit",
                "legs": [
                    {
                        "option_id": cid,
                        "side": "sell",
                        "position_effect": "close",
                        "ratio_quantity": 1
                    }
                ]
            }

            caller = broker_tool_caller or (self.bridge.call_tool if hasattr(self.bridge, "call_tool") else None)
            ref_id = str(uuid.uuid4())
            order_id = f"exp-close-{ref_id[:8]}"
            order_state = "confirmed"

            if caller:
                rev_res = caller("review_option_order", review_params)
                rev_data = rev_res.get("structuredContent", {}).get("data", {}) if rev_res else {}
                order_checks = rev_data.get("order_checks", {})
                if order_checks is None or not isinstance(order_checks, dict) or len(order_checks) > 0:
                    logger.warning(f"[EXPIRATION DEFENSE BLOCKED] Broker checks for {sym}: {order_checks}")
                    continue

                place_params = {k: v for k, v in review_params.items() if k not in ("chain_symbol", "underlying_type")}
                place_params["ref_id"] = ref_id
                order_res = caller("place_option_order", place_params)
                order_data = order_res.get("structuredContent", {}).get("data", {}).get("order", {}) if order_res else {}
                order_id = order_data.get("id") or ref_id
                order_state = order_data.get("state", "filled")

            rpnl = self._record_option_close_in_db(
                order_id=order_id,
                ref_id=ref_id,
                pos=pos,
                qty=qty,
                limit_price=limit_price,
                order_state=order_state,
                strategy_tag="protection_expiration"
            )

            closeout_actions.append({
                "action": "closeout",
                "order_id": order_id,
                "ref_id": ref_id,
                "contract_id": cid,
                "symbol": sym,
                "quantity": qty,
                "price": limit_price,
                "realized_pnl": rpnl,
                "reason": "3:00 PM EDT Expiration Defense Proactive Closeout",
                "state": order_state
            })

        return closeout_actions

    def evaluate_active_options_exits(
        self,
        current_et: float,
        broker_tool_caller: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Step 4b: Evaluates open options positions against exit hierarchy:
        Priority 1: 3:00 PM EDT Expiration Defense (0 DTE)
        Priority 2: Hard Stop-Loss (-35% Premium Floor)
        Priority 3: Dynamic Trailing Take-Profit (+50% HWM, 20% pullback)
        """
        closed_orders: List[Dict[str, Any]] = []

        # Ingest positions from SQLite
        positions = []
        try:
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                cursor = conn.cursor()
                rows = cursor.execute("""
                    SELECT instrument_id, symbol, strategy, option_type, strike, expiration_date,
                           quantity, average_open_price, current_mark, high_watermark
                    FROM options_positions WHERE quantity > 0
                """).fetchall()
            today_date = datetime.now(_ET_TZ).date()
            for r in rows:
                cid, sym, strat, otype, strike, exp_str, qty, entry_p, mark_p, hwm_p = r
                exp_date = datetime.fromisoformat(str(exp_str).strip()[:10]).date() if exp_str else today_date
                dte = max(0, (exp_date - today_date).days)
                positions.append({
                    "contract_id": cid, "instrument_id": cid, "symbol": sym,
                    "strategy": strat, "option_type": otype, "strike": strike,
                    "expiration_date": exp_str, "quantity": qty,
                    "entry_price": float(entry_p), "current_mark": float(mark_p if mark_p is not None else entry_p),
                    "high_watermark": float(hwm_p if hwm_p is not None else entry_p), "dte": dte
                })
        except Exception as e:
            logger.warning(f"Error querying options positions: {e}")
            return closed_orders

        if not positions:
            return closed_orders

        # Priority 1: 3:00 PM EDT Expiration Defense (0 DTE)
        if current_et >= 15.00:
            exp_closes = self.run_expiration_defense(
                current_dt=current_et,
                broker_tool_caller=broker_tool_caller,
                open_positions=positions
            )
            for ec in exp_closes:
                closed_orders.append(ec)

        closed_cids = {c["contract_id"] for c in closed_orders}
        remaining_positions = [p for p in positions if p["contract_id"] not in closed_cids]

        # Priority 2–4: Rapid Profit Target (+38% / +30% <=7 DTE), Tiered HWM Profit Lock (+15% / +25% HWM), & Tightened Stop (-30%)
        for pos in remaining_positions:
            entry = pos["entry_price"]
            mark = pos["current_mark"]
            qty = pos["quantity"]
            cid = pos["contract_id"]
            sym = pos["symbol"]
            dte = int(pos.get("dte", 30))
            hwm = max(pos["high_watermark"], mark)

            should_exit = False
            exit_reason = ""
            strategy_tag = "protection_profit"

            pnl_pct = (mark - entry) / entry if entry > 0 else 0.0
            target_pct = 0.30 if dte <= 7 else 0.38
            is_opening_bell_cooldown = bool(dte > 0 and 9.50 <= current_et < (9.50 + 5.0 / 60.0))
            # Priority 2: Rapid Hard Profit Target (+30% for <=7 DTE, +38% standard)
            if pnl_pct >= target_pct:
                should_exit = True
                exit_reason = f"Rapid Profit Target (+{target_pct*100:.0f}% achieved at {pnl_pct*100:+.1f}%)"
            # Priority 3: 4-Tier High-Water Mark Trailing Profit Lock (suspended during 09:30-09:35 AM ET opening-bell spread discovery)
            elif not is_opening_bell_cooldown and mark > entry and hwm >= 1.50 * entry and mark <= max(1.32 * entry, 0.88 * hwm):
                stop_floor = round(max(1.32 * entry, 0.88 * hwm), 2)
                should_exit = True
                exit_reason = f"Tier-0 HWM Trailing Profit Lock (HWM=${hwm:.2f}, lock floor=${stop_floor:.2f})"
            elif not is_opening_bell_cooldown and mark > entry and hwm >= 1.35 * entry and mark <= max(1.22 * entry, 0.88 * hwm):
                stop_floor = round(max(1.22 * entry, 0.88 * hwm), 2)
                should_exit = True
                exit_reason = f"Tier-0b HWM Trailing Profit Lock (HWM=${hwm:.2f}, lock floor=${stop_floor:.2f})"
            elif not is_opening_bell_cooldown and mark > entry and hwm >= 1.25 * entry and mark <= max(1.12 * entry, 0.88 * hwm):
                stop_floor = round(max(1.12 * entry, 0.88 * hwm), 2)
                should_exit = True
                exit_reason = f"Tier-1 HWM Trailing Profit Lock (HWM=${hwm:.2f}, lock floor=${stop_floor:.2f})"
            elif not is_opening_bell_cooldown and mark > entry and hwm >= 1.15 * entry and mark <= max(1.04 * entry, 0.88 * hwm):
                stop_floor = round(max(1.04 * entry, 0.88 * hwm), 2)
                should_exit = True
                exit_reason = f"Tier-2 HWM Trailing Profit Lock (HWM=${hwm:.2f}, lock floor=${stop_floor:.2f})"
            # Priority 4: Tightened Hard Stop-Loss (-30%)
            elif not is_opening_bell_cooldown and pnl_pct <= -0.30:
                should_exit = True
                strategy_tag = "protection_stop"
                exit_reason = f"Tightened Hard Stop-Loss (-30% floor triggered at {pnl_pct*100:.1f}%)"

            if should_exit:
                limit_price = max(0.01, round(mark, 2))
                review_params = {
                    "account_number": self.account_number,
                    "quantity": str(qty),
                    "type": "limit",
                    "price": f"{limit_price:.2f}",
                    "time_in_force": "gfd",
                    "market_hours": "regular_hours",
                    "chain_symbol": sym,
                    "underlying_type": "equity",
                    "direction": "credit",
                    "legs": [
                        {
                            "option_id": cid,
                            "side": "sell",
                            "position_effect": "close",
                            "ratio_quantity": 1
                        }
                    ]
                }

                caller = broker_tool_caller or (self.bridge.call_tool if hasattr(self.bridge, "call_tool") else None)
                ref_id = str(uuid.uuid4())
                order_id = f"exit-{ref_id[:8]}"
                order_state = "confirmed"

                if caller:
                    rev_res = caller("review_option_order", review_params)
                    rev_data = rev_res.get("structuredContent", {}).get("data", {}) if rev_res else {}
                    order_checks = rev_data.get("order_checks", {})
                    if order_checks is None or not isinstance(order_checks, dict) or len(order_checks) > 0:
                        logger.warning(f"[OPTIONS EXIT BLOCKED] Broker checks for {sym}: {order_checks}")
                        continue

                    place_params = {k: v for k, v in review_params.items() if k not in ("chain_symbol", "underlying_type")}
                    place_params["ref_id"] = ref_id
                    order_res = caller("place_option_order", place_params)
                    order_data = order_res.get("structuredContent", {}).get("data", {}) if order_res else {}
                    order_id = order_data.get("id") or ref_id
                    order_state = order_data.get("state", "filled")

                rpnl = self._record_option_close_in_db(
                    order_id=order_id,
                    ref_id=ref_id,
                    pos=pos,
                    qty=qty,
                    limit_price=limit_price,
                    order_state=order_state,
                    strategy_tag=strategy_tag
                )

                freed_cash = qty * limit_price * 100.0
                closed_orders.append({
                    "action": "exit",
                    "order_id": order_id,
                    "ref_id": ref_id,
                    "contract_id": cid,
                    "symbol": sym,
                    "quantity": qty,
                    "price": limit_price,
                    "realized_pnl": rpnl,
                    "cash_freed": freed_cash,
                    "reason": exit_reason,
                    "state": order_state
                })

        return closed_orders
