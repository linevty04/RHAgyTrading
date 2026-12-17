#!/usr/bin/env python3
"""
Autonomous Non-Destructive Live Radar Scanner (Milestone 5).
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Evaluates live market option chains across high-conviction liquid underlyings
(SOFI, HOOD, PLTR, F) and outputs top mathematical candidates with Greeks,
IV rank, and empirical Monte Carlo win probabilities without placing orders.

Strict Non-Destructive Invariant:
- 100% read-only evaluation.
- Zero orders placed under any circumstances.
"""

from __future__ import annotations

import os
import sys
import json
import math
import uuid
import time
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from .rh_options_bridge import (
        RobinhoodOptionsBridge,
        OptionChain,
        OptionContract,
        OptionQuote,
        OrderBookSnapshot,
        AnalyticalGreeksCalculator,
        CAMPAIGN_ROOT,
        DEFAULT_CACHE_DIR,
        DEFAULT_LOGS_DIR
    )
    from .gpu_options_pricer import (
        GPUOptionsPricer,
        PricingResult
    )
    from .options_strategies import (
        StrategyMatrix,
        StrategyCandidate,
        StrategyType,
        compute_multi_modal_rank_score,
        sort_strategy_candidates,
        calculate_analytical_pop_and_ev,
        _safe_float,
        _safe_int
    )
    from .risk_guard import (
        OptionsRiskGuard,
        RiskBudgetState
    )
    from .osint_radar import (
        OSINTRadar,
        OSINTReport
    )
except ImportError:
    from rh_options_bridge import (
        RobinhoodOptionsBridge,
        OptionChain,
        OptionContract,
        OptionQuote,
        OrderBookSnapshot,
        AnalyticalGreeksCalculator,
        CAMPAIGN_ROOT,
        DEFAULT_CACHE_DIR,
        DEFAULT_LOGS_DIR
    )
    from gpu_options_pricer import (
        GPUOptionsPricer,
        PricingResult
    )
    from options_strategies import (
        StrategyMatrix,
        StrategyCandidate,
        StrategyType,
        compute_multi_modal_rank_score,
        sort_strategy_candidates,
        calculate_analytical_pop_and_ev,
        _safe_float,
        _safe_int
    )
    from risk_guard import (
        OptionsRiskGuard,
        RiskBudgetState
    )
    from osint_radar import (
        OSINTRadar,
        OSINTReport
    )

logger = logging.getLogger("live_radar_scanner")

DEFAULT_REPORTS_DIR = os.path.join(CAMPAIGN_ROOT, "reports")
os.makedirs(DEFAULT_REPORTS_DIR, exist_ok=True)


def evaluate_candidate_path_payoff(
    cand: Union[StrategyCandidate, Dict[str, Any]],
    terminal_prices: Any,
    entry_premium: Optional[float] = None,
) -> Dict[str, float]:
    """
    Computes exact expected net cashflow (EV), break-even probability of profit (prob_profit),
    and separate exercise/ITM probability (prob_itm / prob_exercise) across simulated or fixture
    terminal underlying prices at executable entry prices.

    Example: A $100 call bought for $3.00 expiring at $101.00:
      payoff = $1.00, net cashflow = ($1.00 - $3.00) * 100 = -$200.00
      prob_itm = 1.0, prob_profit = 0.0, expected_value = -200.00.
    """
    is_dict = isinstance(cand, dict)
    strat = str((cand.get("strategy_name") or cand.get("strategy_type") or "") if is_dict else getattr(cand, "strategy_name", "")).lower()
    opt_type = str((cand.get("option_type") or "call") if is_dict else getattr(cand, "option_type", "call")).lower()
    direction = str((cand.get("direction") or "") if is_dict else getattr(cand, "direction", "")).lower()
    if not direction:
        direction = "credit" if strat in ("wheel_csp", "wheel_cc", "bull_put_credit", "bear_call_credit") else "debit"
    strike = _safe_float(cand.get("strike") if is_dict else getattr(cand, "strike", 0.0), 0.0)
    sec_raw = cand.get("secondary_strike") if is_dict else getattr(cand, "secondary_strike", None)
    sec_strike = _safe_float(sec_raw, 0.0) if sec_raw is not None else None

    if entry_premium is not None and float(entry_premium) > 0.0:
        entry_px = float(entry_premium)
    else:
        meta = (cand.get("metadata") or {}) if is_dict else (getattr(cand, "metadata", None) or {})
        if direction == "credit":
            entry_px = _safe_float(
                cand.get("bid") if is_dict else meta.get("bid"),
                abs(_safe_float(cand.get("net_premium") if is_dict else getattr(cand, "net_premium", 0.0), 0.0)),
            )
        else:
            entry_px = _safe_float(
                cand.get("ask") if is_dict else meta.get("ask"),
                abs(_safe_float(cand.get("net_premium") if is_dict else getattr(cand, "net_premium", 0.0), 0.0)),
            )
        if entry_px <= 0.0:
            entry_px = abs(_safe_float(cand.get("mark") if is_dict else meta.get("mark"), 0.0))

    # Support torch.Tensor or Python/numpy sequence
    if HAS_TORCH and isinstance(terminal_prices, torch.Tensor):
        st = terminal_prices.detach().float().reshape(-1)
        if st.numel() == 0:
            return {"expected_value": 0.0, "prob_profit": 0.0, "prob_itm": 0.0, "prob_exercise": 0.0, "entry_premium": entry_px, "cvar_99": 0.0, "var_99": 0.0}
        if sec_strike is not None and sec_strike > 0.0:
            if strat in ("bull_put", "bull_put_credit"):
                short_pay = torch.clamp(strike - st, min=0.0)
                long_pay = torch.clamp(sec_strike - st, min=0.0)
                net_settle = short_pay - long_pay
                pnl = (entry_px - net_settle) * 100.0
                itm_mask = short_pay > 0.0
            elif strat in ("bear_call", "bear_call_credit"):
                short_pay = torch.clamp(st - strike, min=0.0)
                long_pay = torch.clamp(st - sec_strike, min=0.0)
                net_settle = short_pay - long_pay
                pnl = (entry_px - net_settle) * 100.0
                itm_mask = short_pay > 0.0
            elif strat in ("bull_call", "bull_call_debit"):
                long_pay = torch.clamp(st - strike, min=0.0)
                short_pay = torch.clamp(st - sec_strike, min=0.0)
                net_settle = long_pay - short_pay
                pnl = (net_settle - entry_px) * 100.0
                itm_mask = long_pay > 0.0
            else:  # bear_put_debit
                long_pay = torch.clamp(strike - st, min=0.0)
                short_pay = torch.clamp(sec_strike - st, min=0.0)
                net_settle = long_pay - short_pay
                pnl = (net_settle - entry_px) * 100.0
                itm_mask = long_pay > 0.0
        else:
            payoff = torch.clamp(st - strike, min=0.0) if opt_type == "call" else torch.clamp(strike - st, min=0.0)
            itm_mask = payoff > 0.0
            if direction == "credit":
                pnl = (entry_px - payoff) * 100.0
            else:
                pnl = (payoff - entry_px) * 100.0

        ev = float(pnl.mean().item())
        prob_profit = float((pnl > 0.0).float().mean().item())
        prob_itm = float(itm_mask.float().mean().item())
        losses = torch.clamp(-pnl, min=0.0)
        k_tail = max(1, int(0.01 * losses.numel()))
        top_losses, _ = torch.topk(losses, k=k_tail)
        cvar_99 = float(top_losses.mean().item())
        var_99 = float(top_losses[-1].item())
    else:
        prices_list = [float(x) for x in terminal_prices]
        n = len(prices_list)
        if n == 0:
            return {"expected_value": 0.0, "prob_profit": 0.0, "prob_itm": 0.0, "prob_exercise": 0.0, "entry_premium": entry_px, "cvar_99": 0.0, "var_99": 0.0}
        pnls: List[float] = []
        itm_hits = 0
        for s_val in prices_list:
            if sec_strike is not None and sec_strike > 0.0:
                if strat in ("bull_put", "bull_put_credit"):
                    sp = max(0.0, strike - s_val)
                    lp = max(0.0, sec_strike - s_val)
                    p = (entry_px - (sp - lp)) * 100.0
                    is_itm = sp > 0.0
                elif strat in ("bear_call", "bear_call_credit"):
                    sp = max(0.0, s_val - strike)
                    lp = max(0.0, s_val - sec_strike)
                    p = (entry_px - (sp - lp)) * 100.0
                    is_itm = sp > 0.0
                elif strat in ("bull_call", "bull_call_debit"):
                    lp = max(0.0, s_val - strike)
                    sp = max(0.0, s_val - sec_strike)
                    p = ((lp - sp) - entry_px) * 100.0
                    is_itm = lp > 0.0
                else:
                    lp = max(0.0, strike - s_val)
                    sp = max(0.0, sec_strike - s_val)
                    p = ((lp - sp) - entry_px) * 100.0
                    is_itm = lp > 0.0
            else:
                payoff = max(0.0, s_val - strike) if opt_type == "call" else max(0.0, strike - s_val)
                is_itm = payoff > 0.0
                p = ((entry_px - payoff) if direction == "credit" else (payoff - entry_px)) * 100.0
            pnls.append(p)
            if is_itm:
                itm_hits += 1
        ev = sum(pnls) / n
        prob_profit = sum(1 for p in pnls if p > 0.0) / n
        prob_itm = itm_hits / n
        losses_sorted = sorted((max(0.0, -p) for p in pnls), reverse=True)
        k_tail = max(1, int(0.01 * n))
        cvar_99 = sum(losses_sorted[:k_tail]) / k_tail
        var_99 = losses_sorted[k_tail - 1]

    return {
        "expected_value": round(ev, 2),
        "prob_profit": round(prob_profit, 4),
        "prob_itm": round(prob_itm, 4),
        "prob_exercise": round(prob_itm, 4),
        "entry_premium": round(entry_px, 4),
        "cvar_99": round(cvar_99, 2),
        "var_99": round(var_99, 2),
    }


class LiveRadarScanner:
    """
    Autonomous Non-Destructive Live Options Radar Scanner.
    Conforms strictly to PROJECT.md line 135 interface contract.
    """

    def __init__(
        self,
        bridge: Optional[RobinhoodOptionsBridge] = None,
        pricer: Optional[GPUOptionsPricer] = None,
        risk_guard: Optional[OptionsRiskGuard] = None,
        strategy_matrix: Optional[StrategyMatrix] = None,
        osint_radar: Optional[OSINTRadar] = None,
        account_number: str = "YOUR_RH_ACCOUNT_ID"
    ) -> None:
        self.account_number = str(account_number)
        self.bridge = bridge if bridge is not None else RobinhoodOptionsBridge(mode="auto", account_number=self.account_number)

        # Initialize GPU Options Pricer with auto-detected CUDA device
        if pricer is not None:
            self.pricer = pricer
        else:
            device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
            self.pricer = GPUOptionsPricer(device=device)

        # Initialize Risk Guard
        self.risk_guard = risk_guard if risk_guard is not None else OptionsRiskGuard(max_capital=1000.0)

        # Initialize Strategy Matrix
        if strategy_matrix is not None:
            self.strategy_matrix = strategy_matrix
        else:
            self.strategy_matrix = StrategyMatrix(pricer=self.pricer, account_number=self.account_number)

        # Initialize OSINT & Alternative Data Radar
        if osint_radar is not None:
            self.osint_radar = osint_radar
        else:
            sim_offline = (
                getattr(self.bridge, "active_mode", "") == "sim"
                and os.environ.get("RUN_LIVE_API_TESTS") != "1"
            )
            self.osint_radar = OSINTRadar(offline_mode=sim_offline)

        # Hard Non-Destructive Invariant Assertion
        self.is_read_only: bool = True
        assert not hasattr(self, "place_order"), "LiveRadarScanner must NEVER implement order placement."
        assert not hasattr(self, "place_option_order"), "LiveRadarScanner must NEVER implement order placement."
        assert not hasattr(self, "place_equity_order"), "LiveRadarScanner must NEVER implement order placement."

    def scan_live_radar(
        self,
        tickers: Optional[List[str]] = None,
        min_pop: float = 0.70,
        max_strike: float = 12.0,
        top_n: int = 3,
        strategy: str = "all"
    ) -> List[Dict[str, Any]]:
        """
        Scans live market option chains and outputs top mathematical candidates.

        Strict Non-Destructive Invariant:
        Strictly read-only evaluation. Zero orders placed under any circumstances.
        """
        logger.info("[RADAR] Initiating live market scan in STRICT READ-ONLY MODE. Zero order placement permitted.")

        # Default liquid underlyings matching $5-$12 strike constraint
        if tickers is None or len(tickers) == 0:
            active_tickers = ["SOFI", "HOOD", "PLTR", "F"]
        else:
            active_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]

        available_cash = self.risk_guard.get_available_cash()
        all_candidates: List[StrategyCandidate] = []
        osint_reports: Dict[str, OSINTReport] = {}

        eff_min_pop = min_pop / 100.0 if min_pop > 1.0 else min_pop
        strat_filter = strategy.lower().strip() if strategy else "all"

        is_live_bridge = bool(getattr(self.bridge, "is_live", False))
        # Pre-fetch EQUITY positions once for Covered Call checks (NEVER option positions!)
        equity_positions_cache: Optional[List[Dict[str, Any]]] = None
        if strat_filter in ("all", "wheel_cc", "cc", "covered_call", "wheel", "level2"):
            if hasattr(self.bridge, "get_equity_positions") and callable(self.bridge.get_equity_positions):
                try:
                    raw_eq_pos = self.bridge.get_equity_positions()
                    equity_positions_cache = list(raw_eq_pos) if isinstance(raw_eq_pos, list) else []
                except Exception as e_eqp:
                    logger.warning(f"[RADAR] Failed fetching equity positions for covered calls: {e_eqp}")
                    equity_positions_cache = []
            else:
                equity_positions_cache = []

        for symbol in active_tickers:
            try:
                # 1. Ingest Spot Quote & Price Book first so OSINT sediment records true observed spot
                quote_data = self.bridge.get_equity_quote(symbol)
                if not isinstance(quote_data, dict):
                    continue
                eq_is_synthetic = quote_data.get("is_synthetic") is True
                eq_quote_source = str(quote_data.get("quote_source") or ("live_broker" if is_live_bridge else "synthetic_feed"))
                eq_observed_at = quote_data.get("observed_at") or quote_data.get("updated_at")
                if is_live_bridge and (eq_is_synthetic or eq_quote_source != "live_broker"):
                    logger.warning(
                        f"[RADAR] Rejecting non-live/synthetic equity quote for {symbol} "
                        f"(source={eq_quote_source}, is_synthetic={eq_is_synthetic})."
                    )
                    continue
                spot = _safe_float(quote_data.get("last_trade_price", quote_data.get("spot")), 0.0)

                # 0. OSINT Pre-Trade Intelligence & Risk Veto
                if self.osint_radar is not None:
                    try:
                        osint_rep = self.osint_radar.investigate_ticker(symbol, spot_price=spot)
                        osint_reports[symbol] = osint_rep
                        if osint_rep.risk_veto:
                            logger.warning(
                                f"[RADAR] OSINT VETO triggered for {symbol}: {osint_rep.veto_reason}. Skipping ticker."
                            )
                            continue
                    except Exception as e_osint:
                        logger.debug(f"[RADAR] OSINT pre-screening exception for {symbol}: {e_osint}")

                if spot <= 0.0:
                    continue

                book = self.bridge.get_order_book(symbol)
                ofi = book.static_ofi(levels=5) if hasattr(book, "static_ofi") else 0.0

                # 2. Ingest Active Instruments
                contracts = self.bridge.get_instruments(symbol=symbol, state="active")
                if not contracts:
                    continue

                # 3. Retrieve Real-Time Option Quotes (Batch chunked <= 20 UUIDs)
                contract_ids = [c.contract_id for c in contracts]
                quotes: List[OptionQuote] = []
                chunk_size = 20
                for i in range(0, len(contract_ids), chunk_size):
                    chunk = contract_ids[i:i + chunk_size]
                    q_batch = self.bridge.get_quotes(chunk)
                    if q_batch:
                        quotes.extend(q_batch)

                quotes_map: Dict[str, OptionQuote] = {q.contract_id: q for q in quotes}

                # 4. Build Structured Market Data Feed (NEVER fabricate IV=0.45 / artificial bid-ask / OI=100 onto real contracts!)
                market_data: List[Dict[str, Any]] = []
                for c in contracts:
                    q = quotes_map.get(c.contract_id)
                    if not q or q.bid <= 0.0 or q.ask <= 0.0 or q.mark <= 0.0 or q.ask < q.bid:
                        continue
                    q_is_synth = getattr(q, "is_synthetic", False) is True
                    q_source = str(getattr(q, "quote_source", "") or ("live_broker" if is_live_bridge else "synthetic_feed"))
                    q_obs_at = getattr(q, "observed_at", None) or getattr(q, "updated_at", None)
                    if is_live_bridge and (q_is_synth or q_source in ("synthetic_feed", "imputed_bs", "paper", "sim", "simulated")):
                        continue

                    # IV Rank estimation vs 30-day baseline
                    iv_val = _safe_float(q.implied_volatility, 0.0)
                    if iv_val <= 0.0:
                        if is_live_bridge:
                            continue
                        iv_val = 0.40
                    base_iv = 0.40
                    if getattr(self.bridge, "feed", None) is not None and hasattr(self.bridge.feed, "_get_ticker_meta"):
                        meta = self.bridge.feed._get_ticker_meta(symbol)
                        base_iv = meta.get("base_iv", 0.40)
                    iv_min = 0.70 * base_iv
                    iv_max = 1.40 * base_iv
                    iv_rank = max(0.0, min(1.0, (iv_val - iv_min) / (iv_max - iv_min + 1e-6)))

                    market_data.append({
                        "contract": c,
                        "quote": q,
                        "symbol": symbol,
                        "strike": c.strike_price,
                        "strike_price": c.strike_price,
                        "option_type": c.option_type,
                        "expiration_date": c.expiration_date,
                        "dte": max(1, c.days_to_expiration()),
                        "spot": spot,
                        "bid": q.bid,
                        "ask": q.ask,
                        "mark": q.mark,
                        "delta": q.delta,
                        "gamma": q.gamma,
                        "theta": q.theta,
                        "vega": q.vega,
                        "rho": q.rho,
                        "iv": iv_val,
                        "iv_rank": iv_rank,
                        "open_interest": q.open_interest,
                        "contract_id": c.contract_id,
                        "quote_source": q_source,
                        "is_synthetic": q_is_synth,
                        "observed_at": q_obs_at,
                        "underlying_quote_source": eq_quote_source,
                        "underlying_is_synthetic": eq_is_synthetic,
                        "underlying_observed_at": eq_observed_at,
                    })

                if not market_data:
                    continue

                # -------------------------------------------------------------
                # 5. Multi-Strategy Candidate Generation
                # -------------------------------------------------------------

                # A. Tactical Wheel CSPs
                if strat_filter in ("all", "wheel_csp", "csp", "wheel", "level2"):
                    # Genuinely filter CSP strikes to strictly cash-covered boundary
                    csp_data = [item for item in market_data if item["strike"] <= max_strike and (item["strike"] * 100.0) <= available_cash]
                    if csp_data:
                        csps = self.strategy_matrix.scan_wheel_cash_secured_puts(csp_data, available_cash=available_cash)
                        all_candidates.extend(csps)

                # B. Covered Calls (STRICTLY verified against EQUITY stock positions >= 100 uncommitted shares!)
                if strat_filter in ("all", "wheel_cc", "cc", "covered_call", "wheel", "level2"):
                    eq_positions = equity_positions_cache or []
                    has_shares = any(
                        str(p.get("symbol") or "").upper() == symbol
                        and (
                            _safe_float(p.get("shares") if p.get("shares") is not None else p.get("quantity"), 0.0)
                            - _safe_float(p.get("shares_locked") if p.get("shares_locked") is not None else p.get("shares_held_for_options_collateral"), 0.0)
                        ) >= 100.0
                        for p in eq_positions
                    )
                    if has_shares:
                        ccs = self.strategy_matrix.evaluate_wheel_covered_calls(eq_positions, market_data)
                        all_candidates.extend(ccs)
                    elif not is_live_bridge and spot <= max_strike:
                        # Synthetic overlay evaluation on spot strictly in backtest/paper simulation mode
                        hypo_pos = [{"symbol": symbol, "shares": 100, "cost_basis": spot, "asset_type": "equity"}]
                        ccs = self.strategy_matrix.evaluate_wheel_covered_calls(hypo_pos, market_data)
                        all_candidates.extend(ccs)

                # C. Vertical Credit Spreads (Level 3 Ready)
                if strat_filter in ("all", "spread", "spreads", "vertical", "bull_put", "bear_call", "level3"):
                    spread_data = [item for item in market_data if item["strike"] <= max_strike]
                    bull_puts = self.strategy_matrix.evaluate_vertical_spreads(spread_data, spread_type="bull_put", max_risk=available_cash)
                    bear_calls = self.strategy_matrix.evaluate_vertical_spreads(spread_data, spread_type="bear_call", max_risk=available_cash)
                    all_candidates.extend(bull_puts)
                    all_candidates.extend(bear_calls)

                # D. Momentum Breakouts (Level 2)
                if strat_filter in ("all", "momentum", "breakout", "level2"):
                    sentiment_signal = 0.65 if ofi > 0 else (-0.65 if ofi < 0 else 0.35)
                    if abs(sentiment_signal) >= 0.30:
                        catalysts = [{"symbol": symbol, "sentiment": sentiment_signal}]
                        moms = self.strategy_matrix.scan_momentum_breakouts(
                            market_data,
                            catalysts=catalysts,
                            ofi_data={symbol: ofi},
                            available_cash=available_cash
                        )
                        all_candidates.extend(moms)

            except Exception as ex:
                logger.warning(f"[RADAR] Exception processing ticker {symbol}: {ex}")
                continue

        # NEVER silently fall back to simulated scan when a live scan returns empty!
        if not all_candidates and is_live_bridge:
            logger.info("[RADAR] Live market scan returned 0 verified live candidates. Returning empty list (synthetic fallback disabled in live mode).")
            return []

        # -----------------------------------------------------------------
        # 6. GPU Stochastic Re-Evaluation & Exact Path-Cashflow POP/EV Verification
        # -----------------------------------------------------------------
        enhanced_candidates: List[Dict[str, Any]] = []

        for cand in all_candidates:
            try:
                # Filter strike boundary
                if cand.strike > max_strike + 1e-4:
                    continue

                # Extract authentic non-zero quotes (NEVER invent $0.40/$0.44 in live mode)
                cand_bid = _safe_float(cand.metadata.get("bid"), 0.0)
                cand_ask = _safe_float(cand.metadata.get("ask"), 0.0)
                if is_live_bridge and (cand_bid <= 0.0 or cand_ask <= 0.0 or cand_ask < cand_bid):
                    continue
                if cand_bid <= 0.0:
                    cand_bid = abs(cand.net_premium) if cand.net_premium else (cand.max_profit / 100.0 if cand.direction == "credit" else 0.0)
                if cand_ask <= 0.0:
                    cand_ask = abs(cand.net_premium) if cand.net_premium else (cand.max_loss / 100.0 if cand.direction == "debit" else 0.0)
                if cand_bid <= 0.0 or cand_ask <= 0.0:
                    continue
                if cand_ask < cand_bid:
                    if is_live_bridge:
                        continue
                    cand_ask = round(cand_bid + 0.02, 2)

                cand_mark = cand.metadata.get("mark")
                if cand_mark is None or cand_mark <= 0.0:
                    cand_mark = round((cand_bid + cand_ask) / 2.0, 2)

                # Extract authentic contract ID from strategy legs (NEVER invent UUID in live mode)
                real_cid = None
                if hasattr(cand, "legs") and cand.legs and getattr(cand.legs[0], "option_id", None):
                    real_cid = str(cand.legs[0].option_id)
                elif hasattr(cand, "order_payload") and hasattr(cand.order_payload, "legs") and cand.order_payload.legs:
                    real_cid = str(cand.order_payload.legs[0].option_id)
                elif hasattr(cand, "metadata") and isinstance(cand.metadata, dict):
                    real_cid = cand.metadata.get("contract_id") or cand.metadata.get("option_id")
                if not real_cid:
                    if is_live_bridge:
                        continue
                    real_cid = getattr(cand, "contract_id", None) or str(uuid.uuid4())

                pop_val = cand.pop / 100.0 if cand.pop > 1.0 else cand.pop
                prob_itm_val: Optional[float] = None

                # Evaluate GPU Monte Carlo expected net cashflow & break-even POP at executable entry price
                cand_spot = cand.metadata.get("spot")
                if cand_spot is None or cand_spot <= 0.0:
                    cand_spot = cand.strike

                dte_years = max(1.0 / 365.0, cand.dte / 365.0)
                entry_exec_px = cand_bid if cand.direction == "credit" else cand_ask
                sim_res = None
                path_metrics: Optional[Dict[str, float]] = None

                if self.pricer is not None:
                    # Prefer direct path-level cashflow evaluation across terminal prices
                    if hasattr(self.pricer, "gbm_paths") and HAS_TORCH:
                        try:
                            n_paths = 200_000 if getattr(self.pricer, "is_cuda", False) else 25_000
                            paths_t = self.pricer.gbm_paths(
                                S0=cand_spot,
                                mu=0.045,
                                sigma=max(0.05, cand.iv),
                                T=dte_years,
                                steps=1,
                                paths=n_paths,
                            )
                            term_prices = paths_t[-1] if paths_t.dim() > 1 else paths_t
                            path_metrics = evaluate_candidate_path_payoff(
                                cand,
                                term_prices,
                                entry_premium=entry_exec_px,
                            )
                            del paths_t, term_prices
                        except Exception:
                            path_metrics = None

                    if path_metrics is None and getattr(self.pricer, "is_cuda", False):
                        try:
                            sim_res = self.pricer.price_monte_carlo(
                                spot=cand_spot,
                                strike=cand.strike,
                                dte_years=dte_years,
                                risk_free_rate=0.045,
                                iv=cand.iv,
                                option_type=cand.option_type,
                                paths=500_000,
                                position_side="sell" if cand.direction == "credit" else "buy",
                                ask_price=entry_exec_px,
                            )
                        except Exception:
                            sim_res = None

                if path_metrics is not None:
                    pop_val = path_metrics["prob_profit"]
                    prob_itm_val = path_metrics["prob_itm"]
                    cand.expected_value = path_metrics["expected_value"]
                elif sim_res is not None:
                    # Break-even adjusted POP from pricer with ask_price=entry_exec_px
                    if getattr(sim_res, "pop", None) is not None:
                        raw_pop = sim_res.pop if sim_res.pop <= 1.0 else sim_res.pop / 100.0
                        pop_val = round(1.0 - raw_pop, 4) if cand.direction == "credit" else round(raw_pop, 4)
                    # Exact expected net cashflow from discounted expected payoff vs executable entry price
                    expected_terminal_payoff = float(sim_res.price) * math.exp(0.045 * dte_years)
                    if cand.direction == "credit":
                        cand.expected_value = round((entry_exec_px - expected_terminal_payoff) * 100.0, 2)
                    else:
                        cand.expected_value = round((expected_terminal_payoff - entry_exec_px) * 100.0, 2)

                if prob_itm_val is None:
                    # Analytical probability of finishing ITM (exercise), kept distinct from prob_profit
                    try:
                        sigma_eff = max(0.05, float(cand.iv))
                        d2_itm = (math.log(max(1e-6, cand_spot / max(1e-6, cand.strike))) + (0.045 - 0.5 * sigma_eff * sigma_eff) * dte_years) / (sigma_eff * math.sqrt(dte_years))
                        n_d2 = 0.5 * (1.0 + math.erf(d2_itm / math.sqrt(2.0)))
                        prob_itm_val = round(n_d2 if cand.option_type == "call" else (1.0 - n_d2), 4)
                    except Exception:
                        prob_itm_val = round(abs(cand.delta), 4)

                if pop_val < eff_min_pop - 1e-6:
                    continue

                max_risk = max(1.0, cand.max_loss)
                ev_val = cand.expected_value
                ror = round(ev_val / max_risk, 4)

                cand_osint = osint_reports.get(cand.symbol)
                osint_bias = cand_osint.composite_bias if cand_osint else 0.0
                osint_status = "VETO" if (cand_osint and cand_osint.risk_veto) else "APPROVED"

                norm_strat = (
                    ("momentum_put" if str(cand.option_type).lower() == "put" else "momentum_call")
                    if cand.strategy_name == "momentum_breakout"
                    else cand.strategy_name
                )
                legs_dicts = [lg.to_dict() if hasattr(lg, "to_dict") else dict(lg) for lg in (cand.legs or [])]
                primary_leg_side = (
                    str(legs_dicts[0].get("side")).lower()
                    if legs_dicts and legs_dicts[0].get("side")
                    else ("sell" if cand.direction == "credit" else "buy")
                )
                primary_pos_effect = (
                    str(legs_dicts[0].get("position_effect")).lower()
                    if legs_dicts and legs_dicts[0].get("position_effect")
                    else "open"
                )
                signed_delta = (
                    (+abs(cand.delta) if primary_leg_side == "sell" else -abs(cand.delta))
                    if str(cand.option_type).lower() == "put"
                    else (-abs(cand.delta) if primary_leg_side == "sell" else +abs(cand.delta))
                )
                cand_q_src = cand.metadata.get("quote_source") or ("live_broker" if is_live_bridge else "synthetic_feed")
                cand_is_synth = cand.metadata.get("is_synthetic")
                if cand_is_synth is None:
                    cand_is_synth = not is_live_bridge
                cand_obs_at = cand.metadata.get("observed_at")

                cand_dict: Dict[str, Any] = {
                    "candidate_id": cand.candidate_id,
                    "strategy_name": norm_strat,
                    "strategy_type": norm_strat,
                    "symbol": cand.symbol,
                    "ticker": cand.symbol,
                    "option_type": cand.option_type,
                    "direction": cand.direction,
                    "side": primary_leg_side,
                    "leg_side": primary_leg_side,
                    "position_effect": primary_pos_effect,
                    "legs": legs_dicts,
                    "strike": cand.strike,
                    "strike_price": cand.strike,
                    "secondary_strike": cand.secondary_strike,
                    "expiration_date": cand.expiration_date,
                    "dte": cand.dte,
                    "spot_price": cand_spot,
                    "spot": cand_spot,
                    "bid": round(cand_bid, 2),
                    "ask": round(cand_ask, 2),
                    "mark": round(cand_mark, 2),
                    "mid": round(cand_mark, 2),
                    "net_premium": cand.net_premium,
                    "contract_id": real_cid,
                    "delta": cand.delta,
                    "signed_delta": round(signed_delta, 4),
                    "gamma": cand.gamma,
                    "theta": cand.theta,
                    "vega": cand.vega,
                    "rho": getattr(cand, "rho", 0.0),
                    "pop": pop_val,
                    "prob_profit": pop_val,
                    "prob_itm": prob_itm_val,
                    "prob_exercise": prob_itm_val,
                    "pop_pct": round(pop_val * 100.0, 2),
                    "expected_value": round(ev_val, 2),
                    "ev": round(ev_val, 2),
                    "return_on_risk": ror,
                    "roc_annualized": round(cand.roc_annualized, 2),
                    "max_profit": round(cand.max_profit, 2),
                    "max_loss": round(cand.max_loss, 2),
                    "max_risk": round(cand.max_loss, 2),
                    "cvar_99": (
                        path_metrics["cvar_99"]
                        if path_metrics is not None
                        else (round(sim_res.cvar_99, 2) if sim_res else round(cand.max_loss * 0.95, 2))
                    ),
                    "var_99": (
                        path_metrics["var_99"]
                        if path_metrics is not None
                        else (round(sim_res.var_99, 2) if (sim_res and sim_res.var_99 is not None) else round(cand.max_loss * 0.85, 2))
                    ),
                    "collateral_required": round(cand.collateral_required, 2),
                    "collateral": round(cand.collateral_required, 2),
                    "iv": round(cand.iv, 4),
                    "iv_rank": round(cand.iv_rank, 4) if cand.iv_rank is not None else 0.50,
                    "sentiment": round(cand.sentiment, 2),
                    "ofi": round(cand.ofi, 4) if cand.ofi is not None else 0.0,
                    "osint_bias": round(osint_bias, 2),
                    "osint_status": osint_status,
                    "osint_contracts": len(cand_osint.contracts) if cand_osint else 0,
                    "osint_filings": len(cand_osint.filings) if cand_osint else 0,
                    "rank_score": round(cand.rank_score + 0.10 * osint_bias, 4),
                    "pricing_model": "gbm_path_cashflow" if path_metrics is not None else (sim_res.model if sim_res else "analytical_bs"),
                    "sim_device": sim_res.device if sim_res else ("cuda" if getattr(self.pricer, "is_cuda", False) else "cpu"),
                    "quote_source": cand_q_src,
                    "is_synthetic": bool(cand_is_synth),
                    "observed_at": cand_obs_at,
                    "underlying_quote_source": cand.metadata.get("underlying_quote_source"),
                    "underlying_is_synthetic": cand.metadata.get("underlying_is_synthetic"),
                    "underlying_observed_at": cand.metadata.get("underlying_observed_at"),
                    "reasoning": cand.reasoning
                }
                enhanced_candidates.append(cand_dict)
            except Exception as ex:
                logger.warning(f"[RADAR] Candidate evaluation error: {ex}")
                continue

        # -----------------------------------------------------------------
        # 7. Deterministic 5-Tier Sorting & Top N Selection
        # -----------------------------------------------------------------
        sorted_candidates = sorted(
            enhanced_candidates,
            key=lambda c: (
                -round(_safe_float(c.get("rank_score")), 6),
                -round(_safe_float(c.get("pop")), 4),
                -round(_safe_float(c.get("expected_value")), 4),
                round(_safe_float(c.get("strike")), 4),
                str(c.get("symbol"))
            )
        )

        top_candidates = sorted_candidates[:max(1, top_n)]
        logger.info(f"[RADAR] Scan completed. Evaluated {len(all_candidates)} candidates; selected Top {len(top_candidates)}.")
        return top_candidates

    def format_radar_table(self, candidates: List[Dict[str, Any]]) -> str:
        """Convenience method delegating to module-level format_radar_table."""
        return format_radar_table(candidates)

    def export_radar_report(
        self,
        candidates: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        output_dir: Optional[str] = None
    ) -> str:
        """Convenience method delegating to module-level export_radar_report."""
        return export_radar_report(candidates, output_path=output_path, output_dir=output_dir)


def format_radar_table(candidates: List[Dict[str, Any]]) -> str:
    """Generates an ASCII terminal table of radar scan candidates."""
    if not candidates:
        width = 88
        bar = "+" + "-" * (width - 2) + "+"
        return "\n".join([
            bar,
            f"|{'NON-DESTRUCTIVE LIVE OPTIONS RADAR SCANNER':^{width-2}}|",
            bar,
            f"|{'No qualifying options candidates matched the specified criteria.':^{width-2}}|",
            bar
        ])

    headers = ["#", "Symbol", "Strategy", "Side", "Strike", "Exp (DTE)", "Bid/Ask", "IV Rank", "Delta", "POP", "EV ($)", "RoR", "AnnROC", "OSINT"]
    rows = []
    for i, c in enumerate(candidates, 1):
        strat = c.get("strategy_type", c.get("strategy_name", "UNKNOWN"))
        side = str(c.get("option_type", "put")).upper()
        strike_val = _safe_float(c.get("strike", 0.0))
        strike_str = f"${strike_val:.2f}"
        if c.get("secondary_strike"):
            strike_str += f"/{c.get('secondary_strike'):.2f}"
        dte_str = f"{c.get('expiration_date', '')} ({c.get('dte', 0)}d)"
        quote_str = f"${c.get('bid', 0.0):.2f}/${c.get('ask', 0.0):.2f}"
        iv_rank = _safe_float(c.get("iv_rank", 0.5))
        iv_rank_str = f"{iv_rank:.1%}"
        delta = _safe_float(c.get("delta", 0.0))
        pop = _safe_float(c.get("pop", 0.0))
        pop_str = f"{pop:.1%}" if pop <= 1.0 else f"{pop:.1f}%"
        ev = _safe_float(c.get("expected_value", c.get("ev", 0.0)))
        ev_str = f"${ev:+.2f}"
        ror = _safe_float(c.get("return_on_risk", 0.0))
        ror_str = f"{ror:.1%}"
        ann_roc = _safe_float(c.get("roc_annualized", 0.0))
        ann_roc_str = f"{ann_roc:.1f}%"
        osint_bias = _safe_float(c.get("osint_bias", 0.0))
        osint_str = f"{osint_bias:+.2f}" if abs(osint_bias) > 1e-4 else "0.00"

        rows.append([
            str(i),
            str(c.get("symbol", c.get("ticker", ""))),
            str(strat),
            side,
            strike_str,
            dte_str,
            quote_str,
            iv_rank_str,
            f"{delta:+.2f}",
            pop_str,
            ev_str,
            ror_str,
            ann_roc_str,
            osint_str
        ])

    col_widths = [len(h) for h in headers]
    for row in rows:
        for j, val in enumerate(row):
            col_widths[j] = max(col_widths[j], len(val))

    def make_row(cells, pad_left=False):
        parts = []
        for j, val in enumerate(cells):
            w = col_widths[j]
            parts.append(val.rjust(w) if pad_left and j not in (1, 2, 3, 5) else val.ljust(w))
        return "| " + " | ".join(parts) + " |"

    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    title_bar = "+-" + "-" * (sum(col_widths) + 3 * (len(col_widths) - 1)) + "-+"
    title = f"| {'NON-DESTRUCTIVE LIVE OPTIONS RADAR SCANNER - TOP CANDIDATES':^{len(title_bar)-4}} |"

    output = [
        title_bar,
        title,
        sep,
        make_row(headers),
        sep
    ]
    for row in rows:
        output.append(make_row(row, pad_left=True))
    output.append(sep)
    return "\n".join(output)


def export_radar_report(
    candidates: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    output_dir: Optional[str] = None
) -> str:
    """Saves structured scan results to a timestamped JSON report."""
    if output_path is None:
        target_dir = output_dir or DEFAULT_REPORTS_DIR
        os.makedirs(target_dir, exist_ok=True)
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        target_path = os.path.join(target_dir, f"radar_scan_{timestamp_str}.json")
    else:
        target_path = output_path
        parent_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(parent_dir, exist_ok=True)

    report_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "radar_version": "1.0.0",
        "total_candidates": len(candidates),
        "candidates": candidates
    }

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    return target_path
