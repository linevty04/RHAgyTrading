"""Observed option-chain research. No synthetic quotes and no order-placement methods."""
import json
import logging
import math
import re
import statistics
import time
import zoneinfo
from datetime import datetime,timezone,timedelta
from pathlib import Path
from .discovery_common import Worker,finite
from .locking import cuda_gpu_burst_lock
from .portfolio_greeks import resolve_symbol_cluster
from .risk import validate_quote
from .types import utcnow, parse_timestamp, normalize_utc_iso

LOG = logging.getLogger(__name__)
_NY_TZ = zoneinfo.ZoneInfo("America/New_York")
# Only SPY, QQQ, and IWM trade in $0.01 increments at all price levels >= $3.00 under the OCC Penny Interval Program.
ALL_PRICE_PENNY_SYMBOLS = frozenset({"SPY", "QQQ", "IWM"})
# Inverse-beta Safe-Haven Treasury ETFs: flight-to-safety CALL-aligned in equity BEAR_DEFENSIVE crashes;
# PUTS require explicit bond-selloff / rate-spike confirmation.
SAFE_HAVEN_TREASURY_SYMBOLS = frozenset({"TLT", "IEF", "SHY", "BND", "AGG", "TMF"})
# Spot crypto tickers & leveraged/inverse crypto ETFs strictly excluded from dynamic equity option discovery
_DYNAMIC_CRYPTO_AND_DERIVATIVE_EXCLUSIONS = frozenset({
    "BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "AVAX", "SHIB", "LTC", "BCH", "LINK", "UNI", "AAVE",
    "MATIC", "POL", "DOT", "ATOM", "ETC", "XLM", "COMP", "PEPE", "WIF", "BONK", "SUI", "TON", "TRX",
    "NEAR", "APT", "ARB", "OP", "FIL", "ICP", "HBAR", "VET", "ALGO", "SAND", "MANA", "CRV", "MKR",
    "LDO", "RNDR", "FET", "TAO", "PENGU", "WLFI", "FLOKI", "POPCAT", "PNUT", "ENA", "ONDO", "PENDLE",
    "JUP", "PYTH", "TIA", "SEI", "STRK", "ZRO", "EIGEN", "BERA",
    "BITX", "BITI", "BITU", "SBIT", "ETHT", "ETHU", "SETH", "MSTB", "BTCO", "ARKB", "HODL", "EZBC",
    "GBTC", "ETHE", "BITO", "FBTC", "FETH",
})
_VALID_OPTION_EQUITY_SYMBOL_RE = re.compile(r"^[A-Z]{1,5}$")


def _extract_option_prev_close(quote):
    """Extracts prior session close price from a Robinhood option quote payload if available."""
    if not isinstance(quote, dict):
        return None
    for key in ("previous_close_price", "adjusted_previous_close_price", "previous_close", "close.price"):
        val = finite(quote.get(key))
        if val is not None and val > 0.0:
            return float(val)
    cls_obj = quote.get("close")
    if isinstance(cls_obj, dict):
        val = finite(cls_obj.get("price") if "price" in cls_obj else cls_obj.get("amount"))
        if val is not None and val > 0.0:
            return float(val)
    return None


def compute_option_exhaustion_penalty(
    option_intraday_chg_pct,
    *,
    soft_start=0.28,
    max_chg=0.45,
    max_penalty=0.04,
):
    """
    Computes a gentle soft ranking penalty (in expected-return units) for intraday option moves
    in the late-chase zone (`+28%..+45%`) so fresher contracts (`+5%..+25%`) rank ahead of chases.
    """
    chg = finite(option_intraday_chg_pct)
    eff_soft_start = min(float(soft_start), max(0.15, float(max_chg) - 0.12))
    if chg is None or chg <= eff_soft_start:
        return 0.0
    span = max(0.05, float(max_chg) - eff_soft_start)
    frac = min(1.5, max(0.0, (chg - eff_soft_start) / span))
    return round(min(float(max_penalty), frac * 0.03), 4)


def select_dynamic_discovery_option_symbols(
    *,
    discovery_candidates=None,
    discover_health=None,
    core_universe=None,
    held_symbols=None,
    macro_regime=None,
    momentum_features=None,
    cat_net_map=None,
    news_catalysts=None,
    physics_map=None,
    universe_map=None,
    earnings_risk_map=None,
    recently_sold_symbols=None,
    illiquid_blacklist=None,
    breaking_catalyst_symbols=None,
    max_slots=3,
    min_spot=5.0,
    min_market_cap=100_000_000.0,
    min_dollar_volume=2_000_000.0,
    is_holiday_week=False,
):
    """
    Deterministically selects up to `max_slots` (default 3) live non-core dynamic discovery
    optionable equity symbols from `discovery_candidates` (enriched with `discover_health`,
    `momentum_features`, `news_catalysts`/`cat_net_map`, `physics_map`, and `universe_map`).

    Excludes:
    - Symbols already in `core_universe` (the 36 hardcoded core symbols) or `held_symbols`
    - Symbols on the 24h `illiquid_blacklist` (max_oi < 250 or min_spread > 12% in option_research)
    - Crypto tickers/pairs, leveraged/inverse/derivative ETFs, warrants/preferreds/OTC symbols
    - Penny stocks (`spot < min_spot`), microcaps (`< $100M`), illiquid dollar volume (`< $2M`),
      explicitly non-optionable or liquidity-failed symbols, and severe crash/parabolic halt traps.

    Supports breaking-catalyst high-liquidity non-core fast-path into up to 1 dynamic slot,
    scores remaining candidates symmetrically by regime-aligned opportunity (unusual_options,
    intraday_momentum_options / bearish negative-mover option flow, catalysts, momentum, volume),
    and guarantees directional diversity (both bullish Calls & bearish Puts) in
    NEUTRAL_ROTATION / intraday_bull_reversal / holiday sessions.
    """
    slots = max(0, int(max_slots or 0))
    if slots <= 0:
        return []

    from .news_worker import is_non_equity_instrument

    core_set = {str(s).strip().upper() for s in (core_universe or []) if str(s).strip()}
    held_set = {str(s).strip().upper() for s in (held_symbols or []) if str(s).strip()}
    sold_set = {str(s).strip().upper() for s in (recently_sold_symbols or []) if str(s).strip()}
    blacklist_set = {str(s).strip().upper() for s in (illiquid_blacklist or []) if str(s).strip()}
    breaking_cat_set = {str(s).strip().upper() for s in (breaking_catalyst_symbols or []) if str(s).strip()}
    u_map = universe_map if isinstance(universe_map, dict) else {}
    mom_map = momentum_features if isinstance(momentum_features, dict) else {}
    phys_map = physics_map if isinstance(physics_map, dict) else {}
    earn_map = earnings_risk_map if isinstance(earnings_risk_map, dict) else {}

    # Build unified catalyst net map from cat_net_map + optional control.db news_catalysts payload
    eff_cat_map = {}
    if isinstance(cat_net_map, dict):
        for k, v in cat_net_map.items():
            fv = finite(v)
            if k and fv is not None:
                eff_cat_map[str(k).strip().upper()] = float(fv)
    if isinstance(news_catalysts, dict):
        nc_items = news_catalysts.get("catalysts") if isinstance(news_catalysts.get("catalysts"), (list, dict)) else news_catalysts
        if isinstance(nc_items, dict):
            for k, v in nc_items.items():
                ku = str(k).strip().upper()
                if not ku or ku in eff_cat_map:
                    continue
                if isinstance(v, dict):
                    fv = finite(v.get("net_score") if "net_score" in v else (v.get("score") if "score" in v else v.get("direction")))
                else:
                    fv = finite(v)
                if fv is not None:
                    eff_cat_map[ku] = float(fv)
        elif isinstance(nc_items, list):
            for item in nc_items:
                if not isinstance(item, dict):
                    continue
                ku = str(item.get("symbol") or "").strip().upper()
                if not ku or ku in eff_cat_map:
                    continue
                d_v = finite(item.get("direction"))
                s_v = finite(item.get("score"), 1.0)
                if d_v is not None:
                    eff_cat_map[ku] = float(d_v * (s_v if s_v is not None else 1.0))

    # Gather raw candidate records from discovery_candidates (+ discover_health top_symbols fallback)
    raw_items = []
    seen_raw_syms = set()
    if isinstance(discovery_candidates, dict):
        dc_list = discovery_candidates.get("candidates") or []
    elif isinstance(discovery_candidates, list):
        dc_list = discovery_candidates
    else:
        dc_list = []
    for item in dc_list:
        if isinstance(item, dict) and item.get("symbol"):
            sym_i = str(item["symbol"]).strip().upper()
            if sym_i and sym_i not in seen_raw_syms:
                raw_items.append(item)
                seen_raw_syms.add(sym_i)
    if isinstance(discover_health, dict):
        for sym_h in (discover_health.get("top_symbols") or []):
            sym_hu = str(sym_h or "").strip().upper()
            if sym_hu and sym_hu not in seen_raw_syms:
                u_row = u_map.get(sym_hu) if isinstance(u_map.get(sym_hu), dict) else {}
                u_pay = u_row.get("payload") if isinstance(u_row.get("payload"), dict) else {}
                if u_row or sym_hu in eff_cat_map or sym_hu in mom_map:
                    raw_items.append({
                        "symbol": sym_hu,
                        "name": u_row.get("name", ""),
                        "sources": list(u_row.get("sources") or []),
                        "scanner": u_pay.get("scanner") or {},
                        "fundamentals": u_pay.get("fundamentals") or {},
                        "discovery_score": 55.0,
                    })
                    seen_raw_syms.add(sym_hu)
    # Fast-path injection for breaking-catalyst high-liquidity non-core symbols (age <= 30m, |cat_net| >= 0.45)
    for sym_bc in sorted(breaking_cat_set):
        if sym_bc and sym_bc not in seen_raw_syms and sym_bc not in core_set and sym_bc not in held_set and sym_bc not in sold_set and sym_bc not in blacklist_set:
            u_row = u_map.get(sym_bc) if isinstance(u_map.get(sym_bc), dict) else {}
            u_pay = u_row.get("payload") if isinstance(u_row.get("payload"), dict) else {}
            if u_row or abs(float(eff_cat_map.get(sym_bc, 0.0))) >= 0.45:
                raw_items.append({
                    "symbol": sym_bc,
                    "name": u_row.get("name", ""),
                    "sources": list(u_row.get("sources") or []),
                    "scanner": u_pay.get("scanner") or {},
                    "fundamentals": u_pay.get("fundamentals") or {},
                    "discovery_score": 65.0,
                    "breaking_catalyst_fastpath": True,
                })
                seen_raw_syms.add(sym_bc)
    if not raw_items:
        return []

    # Resolve macro regime context
    if isinstance(macro_regime, dict):
        reg_str = str(macro_regime.get("regime") or "").strip().upper()
        is_bull_rev = bool(macro_regime.get("intraday_bull_reversal"))
        is_bear = (not is_bull_rev) and (bool(macro_regime.get("is_bearish")) or reg_str.startswith("BEAR"))
        is_bull = is_bull_rev or (not is_bear and (bool(macro_regime.get("is_bullish")) or reg_str.startswith("BULL")))
    else:
        reg_str = str(macro_regime or "").strip().upper()
        is_bull_rev = False
        is_bear = reg_str.startswith("BEAR")
        is_bull = (not is_bear) and reg_str.startswith("BULL")
    is_neutral = (not is_bear) and (not is_bull)

    scored = []
    breaking_fastpath_scored = []
    for cand in raw_items:
        if not isinstance(cand, dict):
            continue
        sym = str(cand.get("symbol") or "").strip().upper()
        if not sym or sym in core_set or sym in held_set or sym in sold_set or sym in blacklist_set:
            continue
        # Strictly exclude crypto pairs/tickers, non-standard suffixes, OTC/warrants, and leveraged/inverse ETFs
        if (
            sym in _DYNAMIC_CRYPTO_AND_DERIVATIVE_EXCLUSIONS
            or "-USD" in sym
            or "/USD" in sym
            or sym.endswith("USDT")
            or sym.endswith("USDC")
            or not _VALID_OPTION_EQUITY_SYMBOL_RE.match(sym)
        ):
            continue
        atype = str(cand.get("asset_type") or cand.get("instrument_type") or "").strip().upper()
        if atype and atype not in ("EQUITY", "STOCK", "CS", "COMMON_STOCK"):
            continue
        if cand.get("liquidity_qualified") is False or cand.get("optionable_hint") is False or cand.get("optionable") is False:
            continue

        u_row = u_map.get(sym) if isinstance(u_map.get(sym), dict) else {}
        u_pay = u_row.get("payload") if isinstance(u_row.get("payload"), dict) else {}
        co_name = str(cand.get("name") or u_row.get("name") or "").strip()
        if is_non_equity_instrument(co_name, sym, allow_etf=False):
            continue

        scanner = cand.get("scanner") if isinstance(cand.get("scanner"), dict) else {}
        if not scanner and isinstance(u_pay.get("scanner"), dict):
            scanner = u_pay["scanner"]
        fundamentals = cand.get("fundamentals") if isinstance(cand.get("fundamentals"), dict) else {}
        if not fundamentals and isinstance(u_pay.get("fundamentals"), dict):
            fundamentals = u_pay["fundamentals"]

        is_scanner_stale = bool(cand.get("scanner_stale"))
        live_tag_pool = (
            list(cand.get("live_scanner_tags") or [])
            + list(cand.get("scanner_tags") or [])
            + ([] if is_scanner_stale else (list(cand.get("sources") or []) + list(u_row.get("sources") or [])))
        )
        sources = {
            str(s).strip().lower()
            for s in live_tag_pool
            if str(s).strip()
        }
        has_unusual_opt = (not is_scanner_stale) and (("unusual_options" in sources) or bool(cand.get("unusual_options")))
        has_mom_opt = (not is_scanner_stale) and (("intraday_momentum_options" in sources) or bool(cand.get("intraday_momentum_options")))
        has_opt_hint = bool(cand.get("optionable_hint") or cand.get("has_liquid_options") or has_unusual_opt or has_mom_opt)
        has_unusual_vol = (not is_scanner_stale) and (("unusual_volume" in sources) or ("intraday_rvol_1h" in sources))
        has_pos_mover = (not is_scanner_stale) and ("positive_movers" in sources)
        has_neg_mover = (not is_scanner_stale) and ("negative_movers" in sources)

        # Resolve underlying spot price cleanly across all candidate/scanner fields
        spot = None
        for sp_cand in (
            cand.get("spot"),
            cand.get("last_price"),
            cand.get("price"),
            cand.get("last"),
            cand.get("close"),
            scanner.get("Last"),
            scanner.get("Ask Price"),
            scanner.get("Close"),
            scanner.get("Price"),
            fundamentals.get("last_price"),
        ):
            fv = finite(sp_cand)
            if fv is not None and fv > 0.0:
                spot = float(fv)
                break
        if spot is not None and spot < float(min_spot):
            continue
        if spot is None and not has_opt_hint:
            continue

        # Market cap & dollar volume liquidity floors
        mcap = None
        for mc_cand in (
            cand.get("market_cap"),
            scanner.get("Market cap"),
            scanner.get("market_cap"),
            fundamentals.get("market_cap"),
        ):
            fv = finite(mc_cand)
            if fv is not None and fv > 0.0:
                mcap = float(fv)
                break
        if mcap is not None and mcap < float(min_market_cap):
            continue

        vol = None
        for v_cand in (cand.get("volume"), scanner.get("Volume"), scanner.get("volume"), fundamentals.get("volume")):
            fv = finite(v_cand)
            if fv is not None and fv > 0.0:
                vol = float(fv)
                break
        dollar_vol = finite(cand.get("dollar_volume"))
        if dollar_vol is None and spot is not None and vol is not None:
            dollar_vol = spot * vol
        if dollar_vol is not None and dollar_vol < float(min_dollar_volume):
            continue

        # Extract intraday % change, relative volume, catalyst score, physics drift, and 5d momentum
        pct_chg = None
        for chg_cand in (
            cand.get("pct_change"),
            cand.get("intraday_pct_change"),
            scanner.get("% Change"),
            scanner.get("pct_change"),
            cand.get("change_pct"),
        ):
            fv = finite(chg_cand)
            if fv is not None:
                pct_chg = float(fv)
                break
        # Reject extreme already-exploded/halted/crash traps (|move| >= 45%)
        if pct_chg is not None and abs(pct_chg) >= 0.45:
            continue

        rvol = finite(
            cand.get("relative_volume") if cand.get("relative_volume") is not None else scanner.get("Relative volume"),
            1.0,
        ) or 1.0

        cat_net = float(eff_cat_map.get(sym, 0.0))
        if abs(cat_net) < 1e-6 and isinstance(cand.get("catalysts"), list) and cand["catalysts"]:
            dirs = [finite(ev.get("direction")) for ev in cand["catalysts"] if isinstance(ev, dict)]
            dirs = [d for d in dirs if d is not None and abs(d) > 0.01]
            if dirs:
                cat_net = float(sum(dirs) / len(dirs))

        # Avoid burning a dynamic discovery slot on an imminent binary earnings IV-crush trap
        e_info = earn_map.get(sym) if isinstance(earn_map.get(sym), dict) else None
        if e_info and e_info.get("binary_earnings_imminent") and abs(cat_net) < 0.85:
            continue

        phys = phys_map.get(sym) if isinstance(phys_map.get(sym), dict) else {}
        if bool(phys.get("osint_risk_veto")):
            continue
        fp_drift = float(finite(phys.get("fokker_planck_pinn_drift"), 0.0) or 0.0)
        osint_b = float(finite(phys.get("osint_bias"), 0.0) or 0.0)
        osint_c = max(0.35, min(1.0, float(finite(phys.get("osint_confidence"), 0.5) or 0.5)))
        mf_vec = (mom_map.get(sym) or {}).get("features") if isinstance(mom_map.get(sym), dict) else None
        mom5 = finite(mf_vec[0]) if (isinstance(mf_vec, (list, tuple)) and len(mf_vec) >= 1) else finite((cand.get("features") or {}).get("momentum_5"))

        # Directional classification (+1 bullish / Call bias, -1 bearish / Put bias, 0 neutral)
        if pct_chg is not None and abs(pct_chg) >= 0.005:
            dir_sig = 1 if pct_chg > 0.0 else -1
        elif abs(cat_net) >= 0.15:
            dir_sig = 1 if cat_net > 0.0 else -1
        elif abs(osint_b) >= 0.35:
            dir_sig = 1 if osint_b > 0.0 else -1
        elif abs(fp_drift) >= 0.01:
            dir_sig = 1 if fp_drift > 0.0 else -1
        elif mom5 is not None and abs(mom5) >= 0.01:
            dir_sig = 1 if mom5 > 0.0 else -1
        elif has_pos_mover and not has_neg_mover:
            dir_sig = 1
        elif has_neg_mover and not has_pos_mover:
            dir_sig = -1
        else:
            dir_bias_s = str(cand.get("direction_bias") or "").strip().lower()
            if dir_bias_s in ("bull", "bullish", "long", "call"):
                dir_sig = 1
            elif dir_bias_s in ("bear", "bearish", "short", "put"):
                dir_sig = -1
            else:
                dir_sig = 0

        # Score candidate deterministically (symmetric between bullish Calls and bearish Puts)
        disc_score = float(finite(cand.get("discovery_score"), 0.0) or 0.0)
        score = min(25.0, max(0.0, disc_score) * 0.25)

        # Option-flow provenance (symmetric: intraday_momentum_options for upside == unusual_options+negative_movers for downside)
        bear_opt_mom = bool(has_unusual_opt and (has_neg_mover or (pct_chg is not None and pct_chg <= -0.015)) and dir_sig < 0)
        if has_unusual_opt or has_mom_opt:
            score += 30.0
            if (has_mom_opt and dir_sig >= 0) or bear_opt_mom:
                score += 8.0
        elif has_opt_hint:
            score += 14.0
        else:
            score -= 15.0

        # Relative volume & unusual volume surge
        score += min(15.0, max(0.0, rvol - 1.0) * 3.0)
        if has_unusual_vol:
            score += 5.0

        # Catalyst, OSINT radar & econophysics conviction
        score += min(22.0, abs(cat_net) * 22.0)
        if abs(osint_b) >= 0.25:
            score += min(18.0, abs(osint_b) * osint_c * 24.0)
        score += min(10.0, abs(fp_drift) * 60.0)

        # Active intraday move sweet-spot (2%..18% fresh breakout/breakdown; penalize >28% exhausted spikes)
        if pct_chg is not None:
            abs_m = abs(pct_chg)
            if 0.015 <= abs_m <= 0.18:
                score += min(16.0, abs_m * 100.0)
            elif 0.18 < abs_m <= 0.28:
                score += max(2.0, 16.0 - (abs_m - 0.18) * 100.0)
            elif abs_m > 0.28:
                score -= min(24.0, (abs_m - 0.28) * 130.0)

        # Regime alignment bonus (still allowing strong idiosyncratic counter-regime catalyst plays)
        if is_bear:
            if dir_sig < 0:
                score += 20.0
            elif dir_sig > 0:
                if cat_net >= 0.45 or (has_unusual_opt and has_mom_opt and pct_chg is not None and 0.02 <= pct_chg <= 0.18):
                    score += 5.0
                else:
                    score -= 8.0
        elif is_bull:
            if dir_sig > 0:
                score += 20.0
            elif dir_sig < 0:
                if cat_net <= -0.45 or bear_opt_mom:
                    score += 5.0
                else:
                    score -= 8.0
        else:
            # NEUTRAL_ROTATION: both strong upside Calls and downside Puts are rewarded equally
            if dir_sig != 0:
                score += 14.0

        # Institutional liquidity & small-NAV option affordability sweet-spot
        if mcap is not None:
            if mcap >= 1_000_000_000.0:
                score += 8.0
            elif mcap >= 300_000_000.0:
                score += 4.0
        if spot is not None:
            if 6.0 <= spot <= 100.0:
                score += 6.0
            elif 100.0 < spot <= 200.0:
                score += 2.0
            elif spot > 350.0:
                score -= 4.0

        is_breaking_fp = bool(
            (sym in breaking_cat_set or cand.get("breaking_catalyst_fastpath"))
            and abs(cat_net) >= 0.45
            and (mcap is None or mcap >= 300_000_000.0)
            and (dollar_vol is None or dollar_vol >= 5_000_000.0)
            and (has_opt_hint or (mcap is not None and mcap >= 500_000_000.0))
        )
        if is_breaking_fp:
            score += 18.0
            breaking_fastpath_scored.append((round(score, 6), dir_sig, sym))
        scored.append((round(score, 6), dir_sig, sym))

    if not scored:
        return []

    scored.sort(key=lambda t: (-t[0], t[2]))
    breaking_fastpath_scored.sort(key=lambda t: (-t[0], t[2]))
    fastpath_reserved = breaking_fastpath_scored[0] if breaking_fastpath_scored else None

    # In NEUTRAL_ROTATION, intraday_bull_reversal, or holiday sessions, ensure both bullish & bearish
    # directions are represented when slots >= 2 and strong candidates exist on both sides
    if slots >= 2 and (is_neutral or is_bull_rev or is_holiday_week):
        top_bull = next((t for t in scored if t[1] > 0), None)
        top_bear = next((t for t in scored if t[1] < 0), None)
        if top_bull is not None and top_bear is not None:
            picked = []
            picked_syms = set()
            if fastpath_reserved is not None and fastpath_reserved[2] not in picked_syms and len(picked) < slots:
                picked.append(fastpath_reserved[2])
                picked_syms.add(fastpath_reserved[2])
            for pair_t in sorted((top_bull, top_bear), key=lambda t: (-t[0], t[2])):
                if pair_t[2] not in picked_syms and len(picked) < slots:
                    picked.append(pair_t[2])
                    picked_syms.add(pair_t[2])
            for _, _, s_rem in scored:
                if len(picked) >= slots:
                    break
                if s_rem not in picked_syms:
                    picked.append(s_rem)
                    picked_syms.add(s_rem)
            return picked

    picked_std = []
    picked_std_syms = set()
    if fastpath_reserved is not None and len(picked_std) < slots:
        picked_std.append(fastpath_reserved[2])
        picked_std_syms.add(fastpath_reserved[2])
    for _, _, s_rem in scored:
        if len(picked_std) >= slots:
            break
        if s_rem not in picked_std_syms:
            picked_std.append(s_rem)
            picked_std_syms.add(s_rem)
    return picked_std


def resolve_safe_haven_symbols(cfg=None):
    if isinstance(cfg, dict):
        raw = cfg.get("safe_haven_treasury_symbols")
        if isinstance(raw, (list, tuple, set, frozenset)) and raw:
            return frozenset(str(x).strip().upper() for x in raw if str(x).strip())
    return SAFE_HAVEN_TREASURY_SYMBOLS


def evaluate_safe_haven_regime_gate(
    symbol,
    option_type,
    macro_regime,
    *,
    underlying_r1=None,
    sim_mu_eff=None,
    fp_drift=None,
    r5=None,
    cat_net=0.0,
    safe_haven_symbols=None,
    require_sim_mu=True,
):
    """
    Safe-Haven / Inverse-Beta Regime Alignment Gate:
    - In BEAR_DEFENSIVE (equity risk-off crash), Treasury ETFs (TLT/IEF/SHY/BND/AGG/TMF) act as
      flight-to-safety hedges (CALL-aligned when underlying_r1 >= +0.002 and sim_mu_eff >= 0).
    - Buying PUTS on Safe-Haven Treasury symbols in BEAR_DEFENSIVE is strictly blocked unless
      explicit bond-selloff / rate-spike confirmation holds:
      underlying_r1 <= -0.005 AND sim_mu_eff <= -0.04 AND negative bond momentum.
    Returns (allowed: bool, rejection_reason: Optional[str], regime_aligned_override: Optional[bool]).
    """
    sym_u = str(symbol or "").strip().upper()
    sh_set = (
        frozenset(str(x).strip().upper() for x in safe_haven_symbols if str(x).strip())
        if safe_haven_symbols is not None
        else SAFE_HAVEN_TREASURY_SYMBOLS
    )
    if not sym_u or sym_u not in sh_set:
        return True, None, None

    if isinstance(macro_regime, dict):
        reg_s = str(macro_regime.get("regime") or "").strip().upper()
        is_bear = bool(macro_regime.get("is_bearish") or reg_s.startswith("BEAR"))
        is_bull = bool(macro_regime.get("is_bullish") or reg_s.startswith("BULL"))
    else:
        reg_s = str(macro_regime or "").strip().upper()
        is_bear = reg_s.startswith("BEAR")
        is_bull = reg_s.startswith("BULL")

    opt_t = str(option_type or "").strip().lower()
    r1_f = finite(underlying_r1)
    mu_f = finite(sim_mu_eff)
    fp_f = finite(fp_drift)
    r5_f = finite(r5)
    cat_f = float(cat_net or 0.0)

    if is_bear:
        if opt_t.startswith("p"):
            r1_selloff_ok = (r1_f is not None and r1_f <= -0.005)
            mu_selloff_ok = (mu_f is not None and mu_f <= -0.04) if require_sim_mu else (mu_f is None or mu_f <= -0.04)
            if fp_f is not None and r5_f is not None:
                neg_mom_ok = (fp_f < 0.0 or r5_f < 0.0) and (fp_f < 0.02)
            elif fp_f is not None:
                neg_mom_ok = fp_f < 0.0
            elif r5_f is not None:
                neg_mom_ok = r5_f < 0.0
            else:
                neg_mom_ok = True
            if r1_selloff_ok and mu_selloff_ok and neg_mom_ok and cat_f <= 0.10:
                return True, None, True
            return False, "safe_haven_treasury_put_blocked_in_bear_regime", False
        if opt_t.startswith("c"):
            mu_call_ok = (mu_f is not None and mu_f >= 0.0) if require_sim_mu else (mu_f is None or mu_f >= 0.0)
            fts_call_ok = bool(r1_f is not None and r1_f >= 0.002 and mu_call_ok)
            return True, None, fts_call_ok
    elif is_bull:
        if opt_t.startswith("c"):
            return True, None, bool(r1_f is not None and r1_f >= 0.005 and (mu_f is None or mu_f > 0.045))
        if opt_t.startswith("p"):
            return True, None, bool((r1_f is not None and r1_f <= -0.002) or (mu_f is not None and mu_f < 0.045))
    return True, None, None


def _is_monthly_opex_date(exp_str, available_dates=None):
    """Returns True for standard OCC 3rd-Friday monthly OpEx (or Good-Friday-shifted 3rd Thursday)."""
    try:
        d = datetime.fromisoformat(str(exp_str)[:10]).date()
    except Exception:
        return False
    if d.weekday() == 4 and 15 <= d.day <= 21:
        return True
    if d.weekday() == 3 and 14 <= d.day <= 20:
        fri_iso = (d + timedelta(days=1)).isoformat()
        if available_dates is not None and fri_iso not in available_dates:
            return True
    return False


def compute_intraday_dte_years(
    expiration_str,
    now_dt=None,
    *,
    option_close_offset_minutes: int = 0,
):
    """
    Computes continuous Eastern-Time years remaining until actual NYSE expiration close
    (16:00 ET normal, 13:00 ET on NYSE early-close dates such as Nov 27 / Dec 24, 2026,
    plus optional `option_close_offset_minutes`, e.g. +15 for 13:15 / 16:15 eligible options).
    Eliminates the 1/365 floor that inflated intraday 0-DTE sqrt(T), using actual remaining
    regular-session minutes on 0-DTE and a 0.5-minute epsilon only at/past expiry or on NYSE holidays.
    """
    from datetime import datetime as _real_dt, time as _dt_t, timedelta as _td
    from .calendar import get_nyse_early_close_time, is_nyse_holiday

    min_eps_yrs = 0.5 / (365.0 * 1440.0)
    if now_dt is not None and hasattr(now_dt, "astimezone") and hasattr(now_dt, "date"):
        now_et = now_dt.astimezone(_NY_TZ) if getattr(now_dt, "tzinfo", None) is not None else now_dt.replace(tzinfo=_NY_TZ)
    else:
        now_et = datetime.now(_NY_TZ)
    s_exp = str(expiration_str or "").strip()
    if not s_exp:
        return 14.0 / 365.0
    try:
        exp_date = _real_dt.fromisoformat(s_exp[:10]).date()
    except Exception:
        return 14.0 / 365.0

    is_closed_day = bool(exp_date.weekday() >= 5 or is_nyse_holiday(exp_date))
    ec_t = get_nyse_early_close_time(exp_date) if not is_closed_day else None
    base_close_t = ec_t if ec_t is not None else _dt_t(16, 0)
    close_off = _td(minutes=max(0, int(option_close_offset_minutes or 0)))
    exp_close_et = _real_dt(
        exp_date.year, exp_date.month, exp_date.day,
        base_close_t.hour, base_close_t.minute, 0, tzinfo=_NY_TZ,
    ) + close_off

    if exp_date > now_et.date():
        secs_rem = max(30.0, (exp_close_et - now_et).total_seconds())
        return max(min_eps_yrs, secs_rem / (365.0 * 86400.0))
    if exp_date == now_et.date():
        if is_closed_day:
            return min_eps_yrs
        open_et = _real_dt(exp_date.year, exp_date.month, exp_date.day, 9, 30, 0, tzinfo=_NY_TZ)
        session_mins = max(1.0, (exp_close_et - open_et).total_seconds() / 60.0)
        if now_et < open_et:
            pre_mins = max(0.0, (open_et - now_et).total_seconds() / 60.0)
            eff_mins = session_mins + 0.15 * pre_mins
        elif now_et < exp_close_et:
            eff_mins = max(0.5, (exp_close_et - now_et).total_seconds() / 60.0)
        else:
            eff_mins = 0.5
        return max(min_eps_yrs, eff_mins / (365.0 * 1440.0))
    return min_eps_yrs


def compute_llm_dossier_drift_adjustment(
    dossier,
    *,
    enabled: bool = True,
    now_dt=None,
):
    """D1 fail-closed gate for LLM symbol dossier physical-drift adjustment.

    Requires `enabled=True`, `promoted == True` (fresh unpriced catalyst, |conviction| >= 0.45,
    uncertainty <= 0.40), fresh non-expired `expires_at` & `evidence_at`, and `not risk_veto`.
    Missing, disabled, unpromoted, high-uncertainty, or stale dossiers strictly return `0.0` drift.
    """
    if not enabled:
        return {
            "mu_contrib": 0.0,
            "conviction": 0.0,
            "risk_veto": False,
            "eligible": False,
            "reason": "dossiers_disabled",
        }
    if not isinstance(dossier, dict) or not dossier:
        return {
            "mu_contrib": 0.0,
            "conviction": 0.0,
            "risk_veto": False,
            "eligible": False,
            "reason": "missing_dossier",
        }
    try:
        conv_v = float(dossier.get("conviction") or 0.0)
    except (TypeError, ValueError):
        conv_v = 0.0
    if not math.isfinite(conv_v):
        conv_v = 0.0
    risk_veto = bool(dossier.get("risk_veto"))
    from .downtime_llm import is_dossier_eligible_for_drift

    eligible, reason = is_dossier_eligible_for_drift(dossier, now_dt=now_dt)
    if eligible and not risk_veto:
        mu_contrib = max(-0.16, min(0.16, conv_v * 0.18))
    else:
        mu_contrib = 0.0
    return {
        "mu_contrib": round(float(mu_contrib), 5),
        "conviction": round(float(conv_v), 4),
        "risk_veto": risk_veto,
        "eligible": bool(eligible and not risk_veto),
        "reason": reason,
    }


def evaluate_earnings_iv_crush_veto(
    cand_obj,
    *,
    earnings_risk,
    iv_crush_info,
    dte_val: float,
    nlp_val: float,
    min_severe_sample_events=None,
    cfg=None,
) -> bool:
    """D3 earnings IV-crush veto evaluator with uniform sample-size gating.

    Never extends entry veto from 14 DTE to 21 DTE on `severe` unless
    `historical_event_count >= min_severe_veto_events` (default 3) uniformly for
    both `point_in_time_archive` and `contemporary_chain_proxy` inputs.
    """
    exp_crush_pct = None
    crush_sev = None
    hist_ev_count = 0
    sample_unc = 1.0
    iv_source = "prior_fallback"
    suff_sample = False

    if min_severe_sample_events is not None:
        min_severe_veto_events = max(1, int(min_severe_sample_events))
    elif isinstance(cfg, dict) and cfg.get("earnings_severe_veto_min_events") is not None:
        min_severe_veto_events = max(1, int(cfg.get("earnings_severe_veto_min_events")))
    elif isinstance(cfg, dict) and cfg.get("earnings_iv_crush_min_severe_events") is not None:
        min_severe_veto_events = max(1, int(cfg.get("earnings_iv_crush_min_severe_events")))
    else:
        min_severe_veto_events = 3

    if isinstance(iv_crush_info, dict):
        raw_ecp = iv_crush_info.get("expected_iv_crush_pct")
        if raw_ecp is not None:
            try:
                exp_crush_pct = round(float(raw_ecp), 4)
                cand_obj["expected_iv_crush_pct"] = exp_crush_pct
            except (TypeError, ValueError):
                exp_crush_pct = None
        if iv_crush_info.get("crush_severity"):
            crush_sev = str(iv_crush_info["crush_severity"]).strip().lower()
        elif exp_crush_pct is not None:
            crush_sev = "severe" if exp_crush_pct >= 0.30 else ("moderate" if exp_crush_pct >= 0.18 else "low")
        if crush_sev:
            cand_obj["earnings_crush_severity"] = crush_sev

        raw_cnt = (
            iv_crush_info.get("historical_event_count")
            if iv_crush_info.get("historical_event_count") is not None
            else iv_crush_info.get("sample_prints")
        )
        try:
            hist_ev_count = max(0, int(raw_cnt)) if raw_cnt is not None else 0
        except (TypeError, ValueError):
            hist_ev_count = 0

        raw_unc = iv_crush_info.get("sample_uncertainty")
        try:
            sample_unc = float(raw_unc) if raw_unc is not None else (1.0 if hist_ev_count == 0 else round(1.0 / math.sqrt(hist_ev_count + 1.0), 4))
        except (TypeError, ValueError):
            sample_unc = 1.0

        iv_source = str(iv_crush_info.get("iv_source") or ("contemporary_chain_proxy" if hist_ev_count > 0 else "prior_fallback")).strip().lower()
        explicit_not_sufficient = ("sufficient_sample" in iv_crush_info and iv_crush_info.get("sufficient_sample") is False)
        suff_sample = bool((not explicit_not_sufficient) and (hist_ev_count >= min_severe_veto_events))

        cand_obj["earnings_historical_event_count"] = hist_ev_count
        cand_obj["earnings_sample_uncertainty"] = round(sample_unc, 4)
        cand_obj["earnings_sufficient_sample"] = suff_sample
        cand_obj["earnings_severe_veto_min_events"] = min_severe_veto_events
        cand_obj["earnings_iv_source"] = iv_source

    is_severe_crush = bool(
        ((crush_sev == "severe") or (exp_crush_pct is not None and exp_crush_pct >= 0.30))
        and suff_sample
    )
    e_days = None
    if isinstance(earnings_risk, dict) and earnings_risk.get("days_to_earnings") is not None:
        try:
            e_days = float(earnings_risk["days_to_earnings"])
        except (TypeError, ValueError):
            e_days = None
    e_imminent_base = bool(isinstance(earnings_risk, dict) and earnings_risk.get("binary_earnings_imminent"))
    e_imminent_severe = bool(is_severe_crush and (e_imminent_base or (e_days is not None and 0.0 <= e_days <= 2.0)))
    iv_crush_veto = bool(
        (e_imminent_base and float(dte_val) <= 14.0 and abs(float(nlp_val)) < 0.85)
        or (e_imminent_severe and float(dte_val) <= 21.0 and abs(float(nlp_val)) < 0.95)
    )
    cand_obj["earnings_iv_crush_veto"] = iv_crush_veto
    return iv_crush_veto


def resolve_cvar_outlay_fraction(cand_or_res, outlay_usd: float):
    """R9 explicit unit-based CVaR resolver (ZERO magnitude heuristics such as `> 1.5`).

    Returns `(cvar_usd, cvar_outlay_frac, unit_source)`.
    """
    outlay_v = max(1e-6, float(outlay_usd or 0.0))
    if not isinstance(cand_or_res, dict):
        return None, None, "missing"

    for frac_key, usd_key in (
        ("pathwise_cvar99_outlay_frac", "pathwise_cvar99_usd"),
        ("gpu_stopped_cvar99_outlay_frac", "gpu_stopped_cvar99_usd"),
        ("cvar_99_outlay_frac", "cvar_99_usd"),
        ("gpu_mc_cvar99_outlay_frac", "gpu_mc_cvar99_usd"),
    ):
        f_raw = cand_or_res.get(frac_key)
        u_raw = cand_or_res.get(usd_key)
        if f_raw is not None:
            try:
                frac_v = min(1.0, max(0.0, float(f_raw)))
                usd_v = abs(float(u_raw)) if u_raw is not None else round(frac_v * outlay_v, 2)
                return round(usd_v, 2), round(frac_v, 6), frac_key
            except (TypeError, ValueError):
                pass
        if u_raw is not None:
            try:
                usd_v = abs(float(u_raw))
                frac_v = min(1.0, max(0.0, usd_v / outlay_v))
                return round(usd_v, 2), round(frac_v, 6), usd_key
            except (TypeError, ValueError):
                pass

    unit_tag = str(cand_or_res.get("cvar_unit") or "usd_per_contract").strip().lower()
    for raw_key in ("pathwise_cvar99", "gpu_stopped_cvar99", "stopped_cvar_99", "gpu_mc_cvar99", "cvar_99"):
        raw_v = cand_or_res.get(raw_key)
        if raw_v is not None:
            try:
                val = abs(float(raw_v))
                if unit_tag in ("outlay_fraction", "fraction", "frac"):
                    frac_v = min(1.0, max(0.0, val))
                    usd_v = round(frac_v * outlay_v, 2)
                else:
                    # Producer contract: USD per contract
                    usd_v = round(val, 2)
                    frac_v = min(1.0, max(0.0, val / outlay_v))
                return usd_v, round(frac_v, 6), f"{raw_key}:{unit_tag}"
            except (TypeError, ValueError):
                pass
    return None, None, "missing"


def evaluate_contract(instrument, quote, spot, historical_returns, iv_rank=None, dte_days=None):
    bid=finite(quote.get('bid_price'));ask=finite(quote.get('ask_price'))
    multiplier=finite(instrument.get('trade_value_multiplier'))
    strike=finite(instrument.get('strike_price'))
    if bid is None or ask is None or multiplier is None or strike is None or bid<=0 or ask<bid or multiplier<=0:
        raise ValueError('Invalid observed contract price or multiplier')
    premium=ask*multiplier
    kind=instrument['type']
    if kind not in ('call','put'):raise ValueError('Invalid option type')
    midpoint=(bid+ask)/2
    delta_val=finite(quote.get('delta'))
    eff_spot=spot
    if delta_val is not None:
        if kind=='call' and 0<delta_val<0.48 and eff_spot>strike:
            eff_spot=strike
        elif kind=='put' and -0.48<delta_val<0 and eff_spot<strike:
            eff_spot=strike
    # Actual bid/ask plus 10bp adverse execution allowance on each side; fees remain unknown.
    outcomes=[]
    for ret in historical_returns:
        terminal=eff_spot*(1+ret)
        intrinsic=max(0,terminal-strike) if kind=='call' else max(0,strike-terminal)
        outcomes.append((intrinsic*(1-.001)-ask*(1+.001))*multiplier)
    if len(outcomes) >= 20:
        sorted_out = sorted(outcomes)
        cap_idx = min(len(sorted_out) - 1, int(0.90 * len(sorted_out)))
        tail_cap = sorted_out[cap_idx]
        mean_outcomes = statistics.mean([min(x, tail_cap) for x in outcomes])
    else:
        mean_outcomes = statistics.mean(outcomes) if outcomes else None
    scenarios={}
    for move in (-.30,-.10,0.,.10,.30,.50,1.):
        terminal=eff_spot*(1+move)
        intrinsic=max(0,terminal-strike) if kind=='call' else max(0,strike-terminal)
        scenarios[str(move)]=round((intrinsic-ask)*multiplier,2)
    max_upside = max(scenarios.values()) if scenarios else 0.0
    upside_multiple = round(max_upside / premium, 2) if premium > 0 else 0.0
    is_short_lived = dte_days is not None and dte_days <= 7
    opt_prev_close = _extract_option_prev_close(quote)
    opt_intraday_chg_pct = (
        round((ask - opt_prev_close) / opt_prev_close, 4)
        if (opt_prev_close is not None and opt_prev_close > 0.0)
        else None
    )
    values={'contract_id':instrument['id'],'symbol':instrument['chain_symbol'],'type':kind,
        'expiration':instrument['expiration_date'],'strike':strike,'spot':spot,'multiplier':multiplier,'bid':bid,'ask':ask,
        'quote_at':quote['updated_at'],'observed_at':utcnow(),'source':'robinhood','synthetic':False,
        'spread_fraction':(ask-bid)/midpoint,'open_interest':finite(quote.get('open_interest'),0),
        'volume':finite(quote.get('volume'),0),'iv':finite(quote.get('implied_volatility')) or finite(quote.get('iv')),
        'iv_rank':iv_rank,'greeks':{**{k:finite(quote.get(k)) for k in ('delta','gamma','theta','vega','rho')},'iv':finite(quote.get('implied_volatility')) or finite(quote.get('iv'))},
        'long_maximum_loss_before_fees':premium,'break_even':strike+ask if kind=='call' else strike-ask,
        'expiration_scenario_pnl':scenarios,'empirical_samples':len(outcomes),
        'historical_replay_mean_pnl':mean_outcomes,
        'historical_replay_profit_fraction':sum(x>0 for x in outcomes)/len(outcomes) if outcomes else None,
        'exponential_upside_multiple':upside_multiple, 'is_short_lived':is_short_lived,
        'execution_eligible':False,'status':'research_candidate','fees_included':False,
        'limitations':'Historical overlapping replay is descriptive, not a calibrated forecast. Terminal payoff excludes early exercise, assignment, dividends and intraday exit paths.'}
    if opt_prev_close is not None:
        values['option_prev_close'] = round(opt_prev_close, 4)
        values['option_intraday_chg_pct'] = opt_intraday_chg_pct
    return values


def _resolve_option_bars_per_day(bars, interval=None):
    """Determines regular-session bars/day matching `interval` or inferred bar timestamp cadence."""
    iv_s = str(interval or '').strip().lower()
    if iv_s:
        if iv_s in ('1m', '1min', '1minute', 'minute'):
            return 390.0
        if iv_s in ('5m', '5min', '5minute'):
            return 78.0
        if iv_s in ('10m', '10min', '10minute'):
            return 39.0
        if iv_s in ('15m', '15min', '15minute'):
            return 26.0
        if iv_s in ('30m', '30min', '30minute'):
            return 13.0
        if iv_s in ('1h', '60m', 'hour', '1hour'):
            return 6.5
        if iv_s in ('1d', 'day', 'daily'):
            return 1.0
    dts = []
    for b in (bars or []):
        if not isinstance(b, dict) or b.get('interpolated') is True:
            continue
        ts_raw = b.get('begins_at') or b.get('timestamp') or b.get('start_time') or b.get('as_of')
        if not ts_raw:
            continue
        try:
            dts.append(parse_timestamp(str(ts_raw)))
        except Exception:
            continue
    if len(dts) >= 3:
        deltas = []
        for t0, t1 in zip(dts, dts[1:]):
            ds = (t1 - t0).total_seconds()
            if 30.0 <= ds <= 23400.0:
                deltas.append(ds)
        if deltas:
            med_s = statistics.median(deltas)
            return max(1.0, min(390.0, 23400.0 / max(med_s, 60.0)))
        daily_deltas = [(t1 - t0).total_seconds() for t0, t1 in zip(dts, dts[1:]) if (t1 - t0).total_seconds() >= 43200.0]
        if daily_deltas and not deltas:
            return 1.0
    return 26.0


def compute_option_historicals_metrics(bars, interval=None):
    """
    Computes empirical contract-level realized volatility, favorable excursion POP,
    and MFE/MAE asymmetry directly from Robinhood MCP get_option_historicals OHLC bars,
    strictly ignoring synthetic interpolated gap bars and matching bar cadence annualization.
    """
    closes = []
    highs = []
    lows = []
    for b in (bars or []):
        if not isinstance(b, dict) or b.get('interpolated') is True:
            continue
        c_px = finite(b.get('close_price') if 'close_price' in b else b.get('close'))
        if c_px is None or c_px <= 0.01:
            continue
        h_px = finite(b.get('high_price') if 'high_price' in b else b.get('high'), c_px)
        l_px = finite(b.get('low_price') if 'low_price' in b else b.get('low'), c_px)
        closes.append(float(c_px))
        highs.append(float(max(c_px, h_px or c_px)))
        lows.append(float(min(c_px, l_px or c_px)))
    if len(closes) < 4:
        return None
    log_rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(log_rets) < 3:
        return None
    bar_std = statistics.stdev(log_rets)
    bars_per_day = _resolve_option_bars_per_day(bars, interval=interval)
    ann_opt_vol = min(6.0, max(0.15, bar_std * math.sqrt(bars_per_day * 252.0)))
    win_hits = 0
    mfe_sum = 0.0
    mae_sum = 0.0
    n_win = 0
    step_h = min(8, max(2, len(closes) // 3))
    for idx in range(len(closes) - step_h):
        entry = closes[idx]
        if entry <= 0.01:
            continue
        w_high = max(highs[idx + 1: idx + 1 + step_h])
        w_low = min(lows[idx + 1: idx + 1 + step_h])
        mfe = max(0.0, (w_high - entry) / entry)
        mae = max(0.0, (entry - w_low) / entry)
        mfe_sum += mfe
        mae_sum += mae
        n_win += 1
        if mfe >= 0.12 and mae < 0.22:
            win_hits += 1
    emp_pop = (win_hits / n_win) if n_win > 0 else 0.50
    mfe_mae = (mfe_sum / max(mae_sum, 0.02)) if n_win > 0 else 1.0
    return {
        'contract_realized_vol': round(float(ann_opt_vol), 4),
        'contract_empirical_pop': round(float(max(0.05, min(0.95, emp_pop))), 4),
        'contract_mfe_mae_ratio': round(float(max(0.10, min(10.0, mfe_mae))), 3),
        'contract_bars_count': len(closes),
        'contract_bars_per_day': round(float(bars_per_day), 2),
    }


def compute_stage1_maker_price(
    bid: float,
    ask: float,
    min_ticks: dict | None = None,
    *,
    peg_frac: float = 0.35,
) -> float:
    """
    Computes passive Stage-1 maker entry limit strictly `< ask` when `ask > bid`,
    fixing 2-tick `floor` bid-pinning so `limit_px >= bid + tick` whenever `spread >= 2 * tick`
    and `bid + tick < ask`.
    """
    from .option_strategies import snap_option_price
    ticks = min_ticks or {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
    b = max(0.0, float(bid or 0.0))
    a = max(b, float(ask or 0.0))
    if a <= 0.0:
        return 0.0
    if a <= b:
        return snap_option_price(a, min_ticks=ticks, mode="floor")
    spread = a - b
    cutoff = float(ticks.get("cutoff_price", 3.00))
    tick = float(ticks.get("below_tick", 0.01) if a < cutoff else ticks.get("above_tick", 0.05))
    b_snapped = snap_option_price(b, min_ticks=ticks, mode="floor") if b > 0 else 0.0
    max_maker = max(b_snapped, snap_option_price(max(0.01, a - tick), min_ticks=ticks, mode="floor"))
    pf = max(0.10, min(0.65, float(peg_frac or 0.35)))
    raw_s1 = b + pf * spread
    snapped = snap_option_price(raw_s1, min_ticks=ticks, mode="floor")
    px = min(snapped, max_maker)
    # 2-tick improvement guard: never pin at back of bid queue when >= 2 ticks exist inside the spread
    if spread >= 2.0 * tick - 1e-9:
        improved_bid = snap_option_price(b_snapped + tick, min_ticks=ticks, mode="floor")
        if improved_bid < a - 1e-9 and improved_bid <= max_maker + 1e-9:
            px = max(px, improved_bid)
    if px < b_snapped and b_snapped < a:
        px = b_snapped
    return round(px, 2)


def compute_cmar_option_replay(
    ci_sig: dict,
    *,
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    option_type: str,
    entry_px: float,
    dividend_yield: float = 0.0,
    risk_free_rate: float = 0.045,
) -> dict:
    """
    Replays Mamba-3 CMAR top analog matches through exact BSM option pricing, reading
    `forward_return` (with legacy `'terminal_return'`/`'return'` fallback) and separating
    stock MFE/MAE from option-level MFE/MAE cleanly for both Calls and Puts.
    """
    from .ci_foundation_engine import resolve_ci_horizon_trading_hours
    from .option_sim_tracker import _bsm_option_price_pure

    c_typ = str(option_type or "call").strip().lower()
    is_call = c_typ.startswith("c")
    s_0 = max(0.01, float(spot or 0.0))
    k_0 = max(0.01, float(strike or 0.0))
    iv_0 = max(0.05, float(iv or 0.35))
    px_0 = max(0.01, float(entry_px or 0.01))
    dte_0 = max(0.05, float(dte_days or 14.0))
    hz_hrs = resolve_ci_horizon_trading_hours(
        (ci_sig or {}).get("horizon_key") if isinstance(ci_sig, dict) else None,
        default=1.0,
    ) or 1.0
    if hz_hrs <= 6.5:
        delta_cal_days = hz_hrs / 24.0
    else:
        full_td = math.floor(hz_hrs / 6.5)
        rem_h = hz_hrs - full_td * 6.5
        delta_cal_days = full_td * (365.0 / 252.0) + (rem_h / 24.0)
    # Cap horizon against remaining contract maturity (scaling analog returns proportionally when dte_0 < delta_cal_days)
    if dte_0 < delta_cal_days and delta_cal_days > 1e-6:
        ret_time_ratio = max(0.05, min(1.0, dte_0 / delta_cal_days))
        ret_vol_scale = math.sqrt(ret_time_ratio)
        eff_delta_cal = max(0.01, dte_0 - 0.01)
    else:
        ret_time_ratio = 1.0
        ret_vol_scale = 1.0
        eff_delta_cal = delta_cal_days
    dte_t = max(0.01, dte_0 - eff_delta_cal)
    dte_mid = max(0.01, dte_0 - 0.5 * eff_delta_cal)
    analog_matches = (ci_sig.get("analog_top_matches") or []) if isinstance(ci_sig, dict) else []
    if analog_matches:
        term_rets = []
        opt_mfes = []
        opt_maes = []
        for m in analog_matches[:25]:
            if not isinstance(m, dict):
                continue
            ret_v = m.get("forward_return")
            if ret_v is None:
                ret_v = m.get("terminal_return")
            if ret_v is None:
                ret_v = m.get("return")
            ret_f = float(ret_v or 0.0) * ret_time_ratio
            s_t = max(0.01, s_0 * (1.0 + ret_f))
            v_t = _bsm_option_price_pure(
                spot=s_t, strike=k_0, dte_days=dte_t, iv=iv_0,
                option_type=c_typ, risk_free_rate=risk_free_rate, dividend_yield=dividend_yield,
            )
            opt_r = (v_t - px_0) / px_0
            term_rets.append(opt_r)

            raw_mfe = finite(m.get("mfe"))
            raw_mae = finite(m.get("mae"))
            scaled_mfe = (float(raw_mfe) * ret_vol_scale) if raw_mfe is not None else None
            scaled_mae = (float(raw_mae) * ret_vol_scale) if raw_mae is not None else None
            if is_call:
                fav_stock_ret = max(ret_f, scaled_mfe) if scaled_mfe is not None else max(0.0, ret_f)
                adv_stock_ret = min(ret_f, scaled_mae) if scaled_mae is not None else min(0.0, ret_f)
            else:
                fav_stock_ret = min(ret_f, scaled_mae) if scaled_mae is not None else min(0.0, ret_f)
                adv_stock_ret = max(ret_f, scaled_mfe) if scaled_mfe is not None else max(0.0, ret_f)
            v_fav = _bsm_option_price_pure(
                spot=max(0.01, s_0 * (1.0 + fav_stock_ret)), strike=k_0, dte_days=dte_mid, iv=iv_0,
                option_type=c_typ, risk_free_rate=risk_free_rate, dividend_yield=dividend_yield,
            )
            v_adv = _bsm_option_price_pure(
                spot=max(0.01, s_0 * (1.0 + adv_stock_ret)), strike=k_0, dte_days=dte_mid, iv=iv_0,
                option_type=c_typ, risk_free_rate=risk_free_rate, dividend_yield=dividend_yield,
            )
            opt_mfes.append(max(0.0, opt_r, (v_fav - px_0) / px_0))
            opt_maes.append(min(0.0, opt_r, (v_adv - px_0) / px_0))
        if term_rets:
            opt_mfes.sort()
            opt_maes.sort()
            p75_idx = min(len(opt_mfes) - 1, int(0.75 * len(opt_mfes)))
            p25_idx = max(0, min(len(opt_maes) - 1, int(0.25 * len(opt_maes))))
            return {
                "cmar_option_win_rate": round(sum(1 for r in term_rets if r > 0.0) / len(term_rets), 4),
                "cmar_option_mfe_p75": round(float(opt_mfes[p75_idx]), 4),
                "cmar_option_mae_p25": round(float(opt_maes[p25_idx]), 4),
            }
    raw_wr = float((ci_sig or {}).get("analog_win_rate") or 0.50)
    eff_wr = raw_wr if is_call else (1.0 - raw_wr)
    stk_mfe = float((ci_sig or {}).get("analog_mfe_p75") or 0.0) * ret_vol_scale
    stk_mae = float((ci_sig or {}).get("analog_mae_p25") or 0.0) * ret_vol_scale
    dte_fb = dte_mid
    fav_s = s_0 * (1.0 + max(0.0, stk_mfe)) if is_call else s_0 * (1.0 + min(0.0, stk_mae))
    adv_s = s_0 * (1.0 + min(0.0, stk_mae)) if is_call else s_0 * (1.0 + max(0.0, stk_mfe))
    v_fav_fb = _bsm_option_price_pure(spot=max(0.01, fav_s), strike=k_0, dte_days=dte_fb, iv=iv_0, option_type=c_typ, risk_free_rate=risk_free_rate, dividend_yield=dividend_yield)
    v_adv_fb = _bsm_option_price_pure(spot=max(0.01, adv_s), strike=k_0, dte_days=dte_fb, iv=iv_0, option_type=c_typ, risk_free_rate=risk_free_rate, dividend_yield=dividend_yield)
    return {
        "cmar_option_win_rate": round(max(0.0, min(1.0, eff_wr)), 4),
        "cmar_option_mfe_p75": round(max(0.0, (v_fav_fb - px_0) / px_0), 4),
        "cmar_option_mae_p25": round(min(0.0, (v_adv_fb - px_0) / px_0), 4),
    }


def compute_atm_delta_convexity_bonus(cand_obj: dict, cat_net: float = 0.0) -> tuple[float, bool]:
    """
    Empirical Nov 12-28 Gamma-Convexity Sweet-Spot bonus:
    - 0.38 <= |delta| <= 0.56: 100% empirical WR (+$44.25/trade) -> +0.035..+0.040 ranking bonus
    - |delta| >= 0.62: linear deep-ITM outlay bloat (-$30.40/trade) -> -0.035 penalty (softened on |cat|>=0.85)
    - |delta| < 0.35: OTM decay penalty -> -0.015
    Returns (bonus_score, is_sweet_spot).
    """
    greeks = cand_obj.get("greeks") if isinstance(cand_obj.get("greeks"), dict) else {}
    raw_d = greeks.get("delta") if greeks.get("delta") is not None else cand_obj.get("delta")
    d_val = finite(raw_d)
    if d_val is None:
        return 0.0, False
    ad = abs(float(d_val))
    if 0.38 <= ad <= 0.56:
        peak_prox = max(0.0, 1.0 - abs(ad - 0.47) / 0.09)
        return round(0.030 + 0.010 * peak_prox, 4), True
    if ad >= 0.62:
        pen = -0.010 if abs(float(cat_net or 0.0)) >= 0.85 else -0.035
        return round(pen, 4), False
    if ad < 0.35:
        return -0.015, False
    return 0.0, False


def compute_breeden_litzenberger_pq_divergence(
    surface_pool: list,
    ci_signals_map: dict,
    *,
    risk_free_rate: float = 0.045,
    dividend_yields: dict | None = None,
) -> dict:
    """
    SOTA-2: Extracts the Breeden-Litzenberger market-implied risk-neutral terminal density Q
    directly from live option chain slices:
        q_BL(K_i) = exp(r*T) * d^2 C / dK^2
    and compares Q against Mamba-3 physical density P (from `ci_signals_map`) via directional
    expected-payoff / tail-probability ratio (`bl_pq_edge_ratio`), normalized Wasserstein-1
    divergence (`bl_w1_divergence`), and Mamba-3 Vol-Term Vega Edge (`ci_vega_edge`).

    Returns dict keyed by contract_id -> {bl_pq_edge_ratio, bl_w1_divergence, bl_q_up_prob, ci_vega_edge}.
    """
    if not surface_pool or not isinstance(ci_signals_map, dict):
        return {}
    div_map = dividend_yields if isinstance(dividend_yields, dict) else {}
    slices: dict[tuple[str, str], list] = {}
    for c in surface_pool:
        if not isinstance(c, dict):
            continue
        sym = str(c.get("symbol") or "").strip().upper()
        exp = str(c.get("expiration_date") or c.get("expiration") or "").strip()[:10]
        if not sym or not exp or sym not in ci_signals_map:
            continue
        k = finite(c.get("strike"))
        sp = finite(c.get("spot"))
        bid = finite(c.get("bid"))
        ask = finite(c.get("ask"))
        if k is None or sp is None or bid is None or ask is None or k <= 0.0 or sp <= 0.0 or ask < bid or ask <= 0.0:
            continue
        slices.setdefault((sym, exp), []).append(c)

    out: dict[str, dict] = {}
    for (sym, exp), cands in slices.items():
        ci_sig = ci_signals_map.get(sym)
        if not isinstance(ci_sig, dict) or not ci_sig:
            continue
        spot = float(cands[0].get("spot") or 0.0)
        if spot <= 0.0:
            continue
        dte_days = float(cands[0].get("dte_days") or 14.0)
        T = max(1.0 / 365.0, dte_days / 365.0)
        q_div = float(div_map.get(sym, cands[0].get("dividend_yield") or 0.0) or 0.0)
        disc_r = math.exp(-risk_free_rate * T)
        disc_q = math.exp(-q_div * T)

        # Build call price curve C(K) via live calls + put-call parity synthetic calls
        by_strike: dict[float, list[float]] = {}
        atm_ivs = []
        for c in cands:
            k = float(c["strike"])
            mid = 0.5 * (float(c["bid"]) + float(c["ask"]))
            ctype = str(c.get("type") or c.get("option_type") or "call").lower()
            iv_c = finite((c.get("greeks") or {}).get("iv") if isinstance(c.get("greeks"), dict) else None) or finite(c.get("iv"))
            if iv_c is not None and 0.05 <= iv_c <= 4.0 and abs(k / spot - 1.0) <= 0.15:
                atm_ivs.append(float(iv_c))
            if ctype.startswith("c"):
                c_px = mid
            else:
                c_px = mid + spot * disc_q - k * disc_r
            if math.isfinite(c_px) and c_px >= max(0.0, spot * disc_q - k * disc_r) - 0.15:
                by_strike.setdefault(round(k, 4), []).append(max(0.0, c_px))

        strikes = sorted(by_strike.keys())
        atm_iv = statistics.median(atm_ivs) if atm_ivs else 0.40

        # Extract discrete Breeden-Litzenberger density Q(K_i) on interior strikes
        q_ks: list[float] = []
        q_probs: list[float] = []
        if len(strikes) >= 3:
            c_vals = [statistics.mean(by_strike[k]) for k in strikes]
            # Enforce monotone non-increasing call prices with strike to suppress quote noise
            for i in range(1, len(c_vals)):
                if c_vals[i] > c_vals[i - 1]:
                    c_vals[i] = c_vals[i - 1]
            raw_masses = []
            for i in range(1, len(strikes) - 1):
                dk_l = strikes[i] - strikes[i - 1]
                dk_r = strikes[i + 1] - strikes[i]
                dk_span = strikes[i + 1] - strikes[i - 1]
                if dk_l <= 1e-6 or dk_r <= 1e-6 or dk_span <= 1e-6:
                    continue
                slope_r = (c_vals[i + 1] - c_vals[i]) / dk_r
                slope_l = (c_vals[i] - c_vals[i - 1]) / dk_l
                d2c = (2.0 / dk_span) * (slope_r - slope_l)
                q_dens = max(0.0, math.exp(risk_free_rate * T) * d2c)
                mass = q_dens * (0.5 * dk_span)
                q_ks.append(strikes[i])
                raw_masses.append(mass)
            tot_m = sum(raw_masses)
            if tot_m > 1e-6:
                q_probs = [m / tot_m for m in raw_masses]

        # Reconstruct Mamba-3 physical distribution P scaled to horizon T
        # Prefer daily_5d horizon if available and DTE >= 3, else resolve exact horizon from ref_ci['horizon_key']
        from .ci_foundation_engine import resolve_ci_horizon_trading_hours
        daily_ci = ci_sig.get("daily_5d") if isinstance(ci_sig.get("daily_5d"), dict) else (
            ci_sig.get("horizon_5d") if isinstance(ci_sig.get("horizon_5d"), dict) else None
        )
        use_daily = bool(daily_ci and dte_days >= 3.0 and finite(daily_ci.get("q50")) is not None)
        ref_ci = daily_ci if use_daily else ci_sig
        ref_hz_hrs = resolve_ci_horizon_trading_hours(
            ref_ci.get("horizon_key") if isinstance(ref_ci, dict) else None,
            default=(32.5 if use_daily else 1.0),
        ) or (32.5 if use_daily else 1.0)
        hz_days = max(0.25 / 6.5, float(ref_hz_hrs) / 6.5)
        time_scale = min(3.0, max(0.35, math.sqrt(max(0.25, dte_days * 5.0 / 7.0) / max(0.10, hz_days))))
        p_cont = float(
            finite(ci_sig.get("calibrated_continuation_prob"))
            or finite(ref_ci.get("calibrated_continuation_prob"))
            or finite(ci_sig.get("continuation_prob"))
            or 0.50
        )
        p_cont = max(0.05, min(0.95, p_cont))
        ci_spot_ref_raw = finite(ref_ci.get("spot")) or finite(ci_sig.get("spot")) or spot
        ci_spot_ref = float(ci_spot_ref_raw) if (ci_spot_ref_raw is not None and float(ci_spot_ref_raw) > 0.0) else float(spot)
        raw_q50 = finite(ref_ci.get("q50"))
        raw_q10 = finite(ref_ci.get("q10"))
        raw_q90 = finite(ref_ci.get("q90"))
        # Live `load_ci_signals_map` stores dollar prices in q10/q50/q90; convert price-scale quantiles
        # (> 0.25 * ci_spot_ref) to exact log returns while preserving synthetic log-return test inputs.
        if raw_q50 is not None and ci_spot_ref > 0.0 and float(raw_q50) > 0.25 * ci_spot_ref:
            q50_r = math.log(max(1e-4, float(raw_q50)) / ci_spot_ref)
            q10_r = (
                math.log(max(1e-4, float(raw_q10)) / ci_spot_ref)
                if (raw_q10 is not None and float(raw_q10) > 0.0)
                else (q50_r - 1.28 * atm_iv * math.sqrt(hz_days / 252.0))
            )
            q90_r = (
                math.log(max(1e-4, float(raw_q90)) / ci_spot_ref)
                if (raw_q90 is not None and float(raw_q90) > 0.0)
                else (q50_r + 1.28 * atm_iv * math.sqrt(hz_days / 252.0))
            )
        else:
            q50_r = float(raw_q50) if raw_q50 is not None else 0.0
            q10_r = float(raw_q10) if raw_q10 is not None else (q50_r - 1.28 * atm_iv * math.sqrt(hz_days / 252.0))
            q90_r = float(raw_q90) if raw_q90 is not None else (q50_r + 1.28 * atm_iv * math.sqrt(hz_days / 252.0))
        # Convert Mamba-3 quantiles to mean & sigma at option horizon T
        p_mu_log = max(-0.45, min(0.45, q50_r * (time_scale ** 1.1)))
        p_sig_log = max(0.03, min(1.50, max(abs(q90_r - q10_r) / 2.5631, 0.005) * time_scale))
        # Blend physical upside prob with calibrated Mamba-3 continuation prob
        p_up_from_q = 0.5 * (1.0 + math.erf(p_mu_log / max(1e-6, p_sig_log * math.sqrt(2.0))))
        p_up_prob = max(0.05, min(0.95, 0.55 * p_cont + 0.45 * p_up_from_q))

        # Compute Q upside probability and normalized Wasserstein-1 distance between Q and P
        if q_ks and q_probs:
            q_up_prob = max(0.05, min(0.95, sum(p for k, p in zip(q_ks, q_probs) if k > spot) + 0.5 * sum(p for k, p in zip(q_ks, q_probs) if abs(k - spot) <= 1e-4)))
            # Evaluate discrete P distribution over the same strike grid q_ks
            p_raw = []
            for k in q_ks:
                lr = math.log(max(k, 1e-4) / spot)
                z_p = (lr - p_mu_log) / p_sig_log
                p_raw.append(math.exp(-0.5 * min(40.0, z_p * z_p)))
            p_tot = sum(p_raw)
            p_probs = [x / p_tot for x in p_raw] if p_tot > 1e-12 else [1.0 / len(q_ks)] * len(q_ks)
            # 1D Wasserstein-1 = integral |F_P(x) - F_Q(x)| dx normalized by S * iv * sqrt(T)
            cdf_p = 0.0
            cdf_q = 0.0
            w1_raw = 0.0
            for idx_k in range(len(q_ks) - 1):
                cdf_p += p_probs[idx_k]
                cdf_q += q_probs[idx_k]
                w1_raw += abs(cdf_p - cdf_q) * (q_ks[idx_k + 1] - q_ks[idx_k])
            norm_scale = max(0.10, spot * atm_iv * math.sqrt(T))
            bl_w1 = round(min(3.0, w1_raw / norm_scale), 4)
        else:
            # Clean BSM lognormal Q fallback when <3 strikes present in the slice
            q_mu_log = (risk_free_rate - q_div - 0.5 * atm_iv * atm_iv) * T
            q_sig_log = max(0.03, atm_iv * math.sqrt(T))
            q_up_prob = max(0.05, min(0.95, 0.5 * (1.0 + math.erf(q_mu_log / max(1e-6, q_sig_log * math.sqrt(2.0))))))
            bl_w1 = round(min(3.0, abs(p_mu_log - q_mu_log) / max(0.03, q_sig_log)), 4)
            q_ks = []
            q_probs = []
            p_probs = []

        # Mamba-3 Vol-Term Vega Edge: expected annualized realized vol minus contract IV.
        # Prefer annualized `ci_vol_q50_median`; fallback scales via `ci_vol_q50_ratio * atm_iv`
        # or `(vol_q50 / vol_current) * atm_iv` (never treating raw daily/bar std as annualized IV).
        ci_vol_med = finite(ci_sig.get("ci_vol_q50_median"))
        if ci_vol_med is None:
            vr_top = finite(ci_sig.get("ci_vol_q50_ratio"))
            if vr_top is not None and 0.20 <= float(vr_top) <= 5.0 and atm_iv > 0.0:
                ci_vol_med = float(vr_top) * float(atm_iv)
            else:
                v_cands = []
                for src_v in (ci_sig, daily_ci):
                    if isinstance(src_v, dict):
                        vq = finite(src_v.get("vol_q50"))
                        vc = finite(src_v.get("vol_current"))
                        if vq is not None and vc is not None and float(vc) > 1e-6 and float(vq) > 0.0 and atm_iv > 0.0:
                            ratio_v = max(0.25, min(4.0, float(vq) / float(vc)))
                            v_cands.append(ratio_v * float(atm_iv))
                ci_vol_med = statistics.median(v_cands) if v_cands else None

        for c in cands:
            cid = str(c.get("contract_id") or "")
            if not cid:
                continue
            ctype = str(c.get("type") or c.get("option_type") or "call").lower()
            is_call = ctype.startswith("c")
            k_c = float(c["strike"])
            ask_c = max(0.05, float(c["ask"]))
            iv_c = finite((c.get("greeks") or {}).get("iv") if isinstance(c.get("greeks"), dict) else None) or finite(c.get("iv")) or atm_iv
            # Signed directional log-likelihood ratio between P and Q
            p_dir = p_up_prob if is_call else (1.0 - p_up_prob)
            q_dir = q_up_prob if is_call else (1.0 - q_up_prob)
            llr_dir = math.log(max(0.05, p_dir) / max(0.05, q_dir))
            # If discrete strike grid exists, also blend payoff-level P vs Q advantage
            payoff_edge = 0.0
            if q_ks and q_probs and p_probs:
                ep = sum(p * (max(0.0, k_i - k_c) if is_call else max(0.0, k_c - k_i)) for k_i, p in zip(q_ks, p_probs))
                eq_pay = sum(q * (max(0.0, k_i - k_c) if is_call else max(0.0, k_c - k_i)) for k_i, q in zip(q_ks, q_probs))
                payoff_edge = max(-1.0, min(1.0, (ep - eq_pay) / max(ask_c, 0.15)))
                bl_edge = max(-1.0, min(1.0, 0.55 * max(-1.0, min(1.0, llr_dir)) + 0.45 * payoff_edge))
            else:
                bl_edge = max(-1.0, min(1.0, llr_dir))
            vega_edge = round(float(ci_vol_med) - float(iv_c), 4) if ci_vol_med is not None else 0.0
            out[cid] = {
                "bl_pq_edge_ratio": round(float(bl_edge), 4),
                "bl_w1_divergence": bl_w1,
                "bl_q_up_prob": round(float(q_up_prob), 4),
                "ci_vega_edge": vega_edge,
            }
    return out


def eval_option_eligibility(
    cand_dict,
    sym_name="",
    cat_net=0.0,
    opt_cal=None,
    predict_calibrated_option_ev=None,
    max_candidate_budget=1000.0,
    std_candidate_budget=600.0,
    research_bp=1000.0,
    hard_liq_cap=1000.0,
    real_liq=2000.0,
    eff_padding=500.0,
    today_date=None,
    sniper_mode=False,
    sniper_cfg=None,
    macro_regime=None,
    fp_drift=None,
    r5=None,
    now_dt=None,
):
    """
    Unified Calibrated Net Expectancy Quality Gate (Feature F22 + Sniper Calibration).
    Default (`sniper_mode=False`) evaluates standard F22 thresholds; when `sniper_mode=True`,
    evaluates the empirically validated Stage-1 Maker Sniper Calibration:
    - Tenor corridor: 7 <= DTE <= 35 (reject <= 4 and > 35)
    - Delta corridor: 0.30 <= |delta| <= 0.68 for directional long (0.40..0.68 default); 0.18 <= |delta| <= 0.30 for CSP
    - Maker-aware spread filter: <= 6.0% (6.5% on |NLP| >= 0.65, or <= 2 ticks & <= 7.5% on $0.85..$2.50 options)
    - 1-Day Anti-Knife Momentum Guard: block CALL if r1 <= -1.5% (unless NLP >= +0.85); block PUT if r1 >= +1.5% (unless NLP <= -0.85)
    - GPU Physical POP >= 44.0% & GPU Pathwise EV >= +$0.50 from Stage-1 maker entry
    - Maker-Calibrated Position Net EV >= max(sniper_min_calibrated_ev_usd, sniper_min_calibrated_ev_outlay_frac * outlay)
      (configured live default: max(+$1.50, 0.6% of position outlay); unconfigured fallback: max(+$3.00, 1.0% of outlay))
    - Model fair value entry ceiling: entry_px <= min(gpu_fair, ci_fair) * 1.02
    """
    s_cfg = sniper_cfg if isinstance(sniper_cfg, dict) else {}
    # Always clear stale cached rejection_reason and sniper_qualified before re-evaluating
    cand_dict.pop('rejection_reason', None)
    if sniper_mode:
        cand_dict['sniper_qualified'] = False
    today = today_date or datetime.now(_NY_TZ).date()
    spot_v = float(cand_dict.get('spot') or 0.0)
    if spot_v < 5.0:
        cand_dict['cash_backed_fit'] = False
        cand_dict['position_budget_fit'] = False
        cand_dict['is_sweet_spot_manifold'] = False
        cand_dict['pre_gpu_qualified'] = False
        return False
    net_c = float(cat_net or 0.0)
    kind_c = str(cand_dict.get('type') or '').lower()
    if sniper_mode:
        max_opp_put = float(s_cfg.get('sniper_max_opposing_nlp_put', 0.35))
        max_opp_call = float(s_cfg.get('sniper_max_opposing_nlp_call', -0.50))
        if (kind_c == 'call' and net_c < max_opp_call) or (kind_c == 'put' and net_c > max_opp_put):
            cand_dict['rejection_reason'] = "opposing_catalyst_direction"
            cand_dict['cash_backed_fit'] = False
            cand_dict['position_budget_fit'] = False
            cand_dict['is_sweet_spot_manifold'] = False
            cand_dict['pre_gpu_qualified'] = False
            return False
        # Anti-contradiction CI Rank Gate: block CALLS when ci-proto screams bearish (e.g. HOOD ci_rk=-1.47)
        # and PUTS when ci-proto screams bullish, unless overridden by an extreme verified catalyst (|NLP| >= 0.90)
        # or a verified systemic-flush pattern-shape mean-reversion signal (`pattern_shape_countertrend_override`).
        ci_rk_raw = cand_dict.get('ci_rank_score')
        _ps_ct_override = bool(cand_dict.get('pattern_shape_countertrend_override'))
        if ci_rk_raw is not None and not _ps_ct_override:
            try:
                ci_rk_f = float(ci_rk_raw)
                max_opp_ci_call = float(s_cfg.get('sniper_max_opposing_ci_rank_call', -0.35))
                max_opp_ci_put = float(s_cfg.get('sniper_max_opposing_ci_rank_put', 0.35))
                if (
                    (kind_c == 'call' and ci_rk_f <= max_opp_ci_call and net_c < 0.90)
                    or (kind_c == 'put' and ci_rk_f >= max_opp_ci_put and net_c > -0.90)
                ):
                    cand_dict['rejection_reason'] = "opposing_ci_rank_direction"
                    cand_dict['cash_backed_fit'] = False
                    cand_dict['position_budget_fit'] = False
                    cand_dict['is_sweet_spot_manifold'] = False
                    cand_dict['pre_gpu_qualified'] = False
                    return False
            except (TypeError, ValueError):
                pass
    elif (kind_c == 'call' and net_c < -0.65) or (kind_c == 'put' and net_c > 0.65):
        cand_dict['cash_backed_fit'] = False
        cand_dict['position_budget_fit'] = False
        cand_dict['is_sweet_spot_manifold'] = False
        cand_dict['pre_gpu_qualified'] = False
        return False
    has_aligned_cat = (kind_c == 'call' and net_c >= 0.70) or (kind_c == 'put' and net_c <= -0.70)
    budget_cap = max_candidate_budget if has_aligned_cat else std_candidate_budget
    prem_v = float(cand_dict.get('long_maximum_loss_before_fees') or 1e9)
    c_ask_v = float(cand_dict.get('ask') or (prem_v / 100.0))
    if prem_v >= 1e9 and c_ask_v > 0.0:
        prem_v = c_ask_v * 100.0
    c_bid_px = float(cand_dict.get('bid') or c_ask_v)
    sp_frac_v = float(cand_dict.get('spread_fraction') or 1.0)
    exp_v = str(cand_dict.get('expiration_date') or cand_dict.get('expiration') or '')
    try:
        if exp_v:
            c_dte_v = float(max(0, (datetime.fromisoformat(exp_v[:10]).date() - today).days))
        else:
            raw_dte = cand_dict.get('dte_days')
            c_dte_v = float(raw_dte) if raw_dte is not None else 14.0
    except Exception:
        raw_dte = cand_dict.get('dte_days')
        c_dte_v = float(raw_dte) if raw_dte is not None else 14.0
    cand_dict['dte_days'] = c_dte_v

    greeks_c = cand_dict.get('greeks') or {}
    delta_c = greeks_c.get('delta') if greeks_c.get('delta') is not None else cand_dict.get('delta')
    abs_delta_c = abs(float(delta_c)) if delta_c is not None else 0.50

    # Feature F22 Gate 3: Strictly min_dte-35 DTE (reject <= 4 DTE and > 35 DTE; auto holiday-week floor)
    from .calendar import get_effective_min_dte as _ow_eff_min_dte
    eff_min_dte_v = float(_ow_eff_min_dte(int(s_cfg.get('tenor_min_dte', 7)), config=s_cfg, ref_date=today))
    tenor_ok = bool(eff_min_dte_v <= c_dte_v <= 35.0)
    if c_dte_v <= 4.0:
        cand_dict['rejection_reason'] = "prohibited tenor <= 4 DTE"
        tenor_ok = False
    elif c_dte_v > 35.0:
        cand_dict['rejection_reason'] = f"tenor outside {int(eff_min_dte_v)}-35 DTE corridor"
        tenor_ok = False
    elif not tenor_ok:
        cand_dict['rejection_reason'] = f"tenor outside {int(eff_min_dte_v)}-35 DTE corridor"

    # Feature F22 Gate 4: Delta corridor
    is_csp = bool(cand_dict.get('type') == 'put' and cand_dict.get('strategy_intent') == 'csp')
    if sniper_mode:
        min_dl_s = float(s_cfg.get('sniper_min_abs_delta', 0.30))
        max_dl_s = float(s_cfg.get('sniper_max_abs_delta', 0.68))
        delta_ok = bool((0.18 <= abs_delta_c <= 0.30) if is_csp else (min_dl_s <= abs_delta_c <= max_dl_s))
    else:
        delta_ok = bool((0.18 <= abs_delta_c <= 0.30) if is_csp else (0.40 <= abs_delta_c <= 0.68))

    # Feature F22 Gate 5: Bid-Ask Spread Gate + Sniper Maker-Aware Spread Gate
    ticks_c = cand_dict.get('min_ticks') or {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
    if sniper_mode:
        tick_sz_c = float(ticks_c.get('below_tick', 0.01) if c_ask_v < float(ticks_c.get('cutoff_price', 3.00)) else ticks_c.get('above_tick', 0.05))
        two_tick_ok = bool(
            (0.85 <= c_ask_v <= 2.50)
            and ((c_ask_v - c_bid_px) <= 2.0 * tick_sz_c + 1e-6)
            and (sp_frac_v <= float(s_cfg.get('sniper_two_tick_max_spread_pct', 0.075)))
        )
        max_sp = float(s_cfg.get('sniper_catalyst_max_spread_pct', 0.065)) if abs(net_c) >= 0.65 else float(s_cfg.get('sniper_maker_max_spread_pct', 0.060))
        spread_ok = bool(sp_frac_v <= max_sp or two_tick_ok)
    else:
        max_sp = 0.055 if abs(net_c) >= 0.70 else 0.045
        spread_ok = bool(sp_frac_v <= max_sp)

    # Sniper 1-Day Anti-Knife Counter-Trend Guard (blocks falling-knife calls / parabolic-squeeze puts,
    # unless explicitly authorized by a verified Systemic Market-Flush / Dead-Cat Bounce pattern-shape signal)
    countertrend_ok = True
    _ps_ct_ok = bool(cand_dict.get('pattern_shape_countertrend_override'))
    if sniper_mode and not _ps_ct_ok and cand_dict.get('underlying_r1') is not None:
        r1_val = float(cand_dict['underlying_r1'])
        r1_blk = float(s_cfg.get('sniper_countertrend_r1_block', 0.015))
        if (kind_c == 'call' and r1_val <= -r1_blk and net_c < 0.85) or (kind_c == 'put' and r1_val >= r1_blk and net_c > -0.85):
            countertrend_ok = False
            if tenor_ok:
                cand_dict['rejection_reason'] = "countertrend_r1_falling_knife"

    # Safe-Haven / Inverse-Beta Treasury Regime Alignment (pre-GPU check)
    eff_sym_sh = str(sym_name or cand_dict.get('symbol') or '').strip().upper()
    sh_syms = resolve_safe_haven_symbols(s_cfg)
    eff_fp_sh = fp_drift if fp_drift is not None else cand_dict.get('fp_drift')
    eff_r5_sh = r5 if r5 is not None else cand_dict.get('underlying_r5')
    safe_haven_pre_ok, sh_pre_reason, _ = evaluate_safe_haven_regime_gate(
        eff_sym_sh,
        kind_c,
        macro_regime,
        underlying_r1=cand_dict.get('underlying_r1'),
        sim_mu_eff=cand_dict.get('sim_mu_eff'),
        fp_drift=eff_fp_sh,
        r5=eff_r5_sh,
        cat_net=net_c,
        safe_haven_symbols=sh_syms,
        require_sim_mu=False,
    )
    if not safe_haven_pre_ok and tenor_ok:
        cand_dict['rejection_reason'] = sh_pre_reason

    # Intraday Option-Exhaustion Guard: stop chasing +45%..+100% already-spiked options
    is_held_mon = bool(cand_dict.get('held_only_monitor'))
    opt_prev_c = finite(cand_dict.get('option_prev_close'))
    opt_chg_c = finite(cand_dict.get('option_intraday_chg_pct'))
    if opt_chg_c is None and opt_prev_c is not None and opt_prev_c > 0.0 and c_ask_v > 0.0:
        opt_chg_c = round((c_ask_v - opt_prev_c) / opt_prev_c, 4)
        cand_dict['option_intraday_chg_pct'] = opt_chg_c
    exhaustion_ok = True
    exhaustion_penalty = 0.0
    exhaustion_cfg_disabled = (
        'intraday_option_exhaustion_max_chg_pct' in s_cfg
        and (
            s_cfg.get('intraday_option_exhaustion_max_chg_pct') is None
            or float(s_cfg.get('intraday_option_exhaustion_max_chg_pct') or 0.0) <= 0.0
        )
    )
    if sniper_mode and not is_held_mon and not exhaustion_cfg_disabled and opt_chg_c is not None:
        if opt_prev_c is not None:
            prev_floor_ok = (opt_prev_c >= 0.20)
        else:
            inferred_prev_c = (c_ask_v / (1.0 + opt_chg_c)) if (c_ask_v > 0.0 and (1.0 + opt_chg_c) > 0.05) else None
            prev_floor_ok = (inferred_prev_c is None or inferred_prev_c >= 0.20)
        if prev_floor_ok:
            eval_dt_et = None
            if now_dt is not None and hasattr(now_dt, 'hour'):
                eval_dt_et = now_dt.astimezone(_NY_TZ) if getattr(now_dt, 'tzinfo', None) is not None else now_dt.replace(tzinfo=_NY_TZ)
            else:
                for _ts_k in ('eval_time_et', 'observed_at', 'quote_at'):
                    _raw_ts = cand_dict.get(_ts_k)
                    if _raw_ts:
                        try:
                            eval_dt_et = parse_timestamp(str(_raw_ts)).astimezone(_NY_TZ)
                            break
                        except Exception:
                            pass
            if eval_dt_et is None:
                _now_cur = datetime.now(_NY_TZ)
                eval_dt_et = _now_cur.astimezone(_NY_TZ) if getattr(_now_cur, 'tzinfo', None) is not None else _now_cur
            is_early_sess = bool(getattr(eval_dt_et, 'hour', 12) < 11)
            base_max_chg = float(s_cfg.get('intraday_option_exhaustion_max_chg_pct', 0.45))
            early_max_chg = float(s_cfg.get('intraday_option_exhaustion_early_max_chg_pct', 0.55))
            eff_max_chg = early_max_chg if is_early_sess else base_max_chg
            extreme_aligned_cat = (
                (kind_c == 'call' and net_c >= 0.85)
                or (kind_c == 'put' and net_c <= -0.85)
            )
            if opt_chg_c >= eff_max_chg and not extreme_aligned_cat:
                exhaustion_ok = False
                if tenor_ok and countertrend_ok and safe_haven_pre_ok:
                    cand_dict['rejection_reason'] = "intraday_option_exhaustion"
            else:
                fk_min_raw = s_cfg.get('intraday_option_falling_knife_min_chg_pct', -0.12)
                if fk_min_raw is not None:
                    try:
                        fk_min_chg = float(fk_min_raw)
                    except (TypeError, ValueError):
                        fk_min_chg = 0.0
                    if fk_min_chg < 0.0 and opt_chg_c <= fk_min_chg and not _ps_ct_ok:
                        exhaustion_ok = False
                        if tenor_ok and countertrend_ok and safe_haven_pre_ok:
                            cand_dict['rejection_reason'] = "intraday_option_falling_knife"
            exhaustion_penalty = compute_option_exhaustion_penalty(opt_chg_c, max_chg=eff_max_chg)
    cand_dict['option_exhaustion_penalty'] = exhaustion_penalty

    # Convexity / All-In 1d Break-Even Efficiency Gate: blocks sub-25% IV spread traps (TLT puts, O, XLF)
    convexity_ok = True
    if sniper_mode and not is_held_mon and bool(s_cfg.get('sniper_convexity_gate_enabled', False)):
        iv_conv_raw = greeks_c.get('iv') if greeks_c.get('iv') is not None else cand_dict.get('iv')
        if iv_conv_raw is not None and float(iv_conv_raw) > 0.0:
            from .behavioral_governor import compute_option_convexity_efficiency
            _reg_str_c = str((macro_regime.get('regime') if isinstance(macro_regime, dict) else macro_regime) or '').upper()
            _is_sh_bear_call = bool(eff_sym_sh in sh_syms and kind_c == 'call' and _reg_str_c == 'BEAR_DEFENSIVE')
            _tight_etf_syms = ({'SPY', 'QQQ', 'IWM', 'SLV', 'GDX', 'EWZ', 'XLE', 'IBIT'} | set(sh_syms))
            _allow_tight_etf = bool(s_cfg.get('sniper_allow_tight_etf_convexity', True)) and (eff_sym_sh in _tight_etf_syms)
            conv_res = compute_option_convexity_efficiency(
                spot=spot_v,
                iv=float(iv_conv_raw),
                delta=abs_delta_c,
                bid=c_bid_px,
                ask=c_ask_v,
                gamma=float(greeks_c.get('gamma') or cand_dict.get('gamma') or 0.0),
                theta=float(greeks_c.get('theta') or cand_dict.get('theta') or 0.0),
                net_nlp=net_c,
                min_iv=float(s_cfg.get('sniper_min_iv', 0.25)),
                catalyst_min_iv=float(s_cfg.get('sniper_catalyst_min_iv', 0.20)),
                max_spread_to_1d_sigma=float(s_cfg.get('sniper_max_spread_to_1d_sigma', 0.35)),
                max_all_in_be_ratio=float(s_cfg.get('sniper_max_all_in_be_ratio', 0.45)),
                allow_tight_etf_convexity=_allow_tight_etf,
                is_safe_haven_call_in_bear=_is_sh_bear_call,
                option_type=kind_c,
            )
            cand_dict['convexity_efficiency'] = conv_res
            if not conv_res['passed']:
                convexity_ok = False
                if tenor_ok and countertrend_ok and safe_haven_pre_ok and exhaustion_ok:
                    cand_dict['rejection_reason'] = conv_res['reason']

    cand_dict['is_sweet_spot_manifold'] = bool(
        tenor_ok and delta_ok and spread_ok and countertrend_ok and safe_haven_pre_ok and exhaustion_ok and convexity_ok
    )

    # Entry pricing & strict $100.00 minimum total debit outlay
    maker_strict_ok = True
    entry_px_ref = c_ask_v
    if sniper_mode and not is_held_mon and c_ask_v > 0.0:
        maker_px = float(cand_dict.get('maker_entry_price') or compute_stage1_maker_price(c_bid_px, c_ask_v, ticks_c))
        cand_dict['maker_entry_price'] = round(maker_px, 4)
        if c_ask_v > c_bid_px and maker_px >= c_ask_v:
            maker_strict_ok = False
        if maker_px > 0.0:
            entry_px_ref = maker_px
            prem_v = round(maker_px * float(cand_dict.get('multiplier') or 100.0), 2)

    min_contracts = max(1, int(math.ceil(100.0 / max(prem_v, 1.0)))) if prem_v < 100.0 else 1
    eff_outlay = prem_v * min_contracts
    cand_dict['recommended_min_contracts'] = min_contracts
    cand_dict['effective_min_outlay'] = round(eff_outlay, 2)
    sub_dollar_ok = True
    if not is_held_mon:
        if c_ask_v < 0.65:
            sub_dollar_ok = False
        elif c_ask_v < 0.85 and (sp_frac_v > 0.065 or eff_outlay > min(budget_cap, research_bp, hard_liq_cap)):
            sub_dollar_ok = False
        if c_dte_v <= 7:
            if c_dte_v < 2 or c_ask_v < 0.90:
                sub_dollar_ok = False

    cand_dict['cash_backed_fit'] = (eff_outlay >= 100.0 and eff_outlay <= research_bp and (real_liq - eff_outlay) >= eff_padding)
    cand_dict['position_budget_fit'] = (eff_outlay >= 100.0 and eff_outlay <= budget_cap and eff_outlay <= hard_liq_cap)

    # Pre-GPU deterministic qualification flag
    cand_dict['pre_gpu_qualified'] = bool(
        sub_dollar_ok and
        tenor_ok and
        delta_ok and
        spread_ok and
        countertrend_ok and
        safe_haven_pre_ok and
        exhaustion_ok and
        convexity_ok and
        maker_strict_ok and
        cand_dict.get('liquidity_qualified', True) and
        cand_dict['cash_backed_fit'] and
        cand_dict['position_budget_fit'] and
        not cand_dict.get('cooldown_or_veto_blocked', False)
    )

    gpu_pop_raw = cand_dict.get('gpu_mc_pop')
    mc_ev_raw = cand_dict.get('gpu_mc_ev')
    pw_ev_raw = cand_dict.get('gpu_pathwise_ev')
    # Never optimistically default before GPU enrichment
    if gpu_pop_raw is None or mc_ev_raw is None or pw_ev_raw is None:
        return False

    pw_ev_c = float(pw_ev_raw)
    gpu_pop_c = float(gpu_pop_raw)
    snell_ev_raw = cand_dict.get('gpu_snell_ev')
    if sniper_mode:
        from .option_sim_tracker import compute_effective_stopping_ev
        eff_stop_ev = compute_effective_stopping_ev(pw_ev_c, snell_ev_raw)
        snell_nonneg_ok = (snell_ev_raw is None) or (float(snell_ev_raw) >= 0.0)
        pw_ev_ok = bool(snell_nonneg_ok and eff_stop_ev >= float(s_cfg.get('sniper_min_pathwise_ev_usd', 0.50)))
        pop_ok = bool(gpu_pop_c >= float(s_cfg.get('sniper_min_pop', 0.405)))
    else:
        # Feature F22 Gate 2: GPU Pathwise EV strictly positive (> 0.0)
        pw_ev_ok = bool(pw_ev_c > 0.0)
        pop_ok = True

    # Post-GPU Safe-Haven / Inverse-Beta Treasury Regime Gate (enforces explicit sim_mu_eff <= -0.04 on BEAR puts)
    safe_haven_post_ok, sh_post_reason, sh_align_override = evaluate_safe_haven_regime_gate(
        eff_sym_sh,
        kind_c,
        macro_regime,
        underlying_r1=cand_dict.get('underlying_r1'),
        sim_mu_eff=cand_dict.get('sim_mu_eff'),
        fp_drift=eff_fp_sh,
        r5=eff_r5_sh,
        cat_net=net_c,
        safe_haven_symbols=sh_syms,
        require_sim_mu=True,
    )
    if not safe_haven_post_ok and tenor_ok:
        cand_dict['rejection_reason'] = sh_post_reason

    # Feature F21 & F22: Calibrated Net EV
    from .ci_foundation_engine import resolve_candidate_ci_directional_weight
    cal_ev_ok = False
    cal_ev_usd = 0.0
    if 'calibrated_ev_usd' in cand_dict and cand_dict['calibrated_ev_usd'] is not None:
        cal_ev_usd = float(cand_dict['calibrated_ev_usd'])
    elif 'calibrated_expected_ev_usd' in cand_dict and cand_dict['calibrated_expected_ev_usd'] is not None:
        cal_ev_usd = float(cand_dict['calibrated_expected_ev_usd'])
    elif (
        predict_calibrated_option_ev is not None
        and isinstance(opt_cal, dict)
        and isinstance(opt_cal.get('weights'), dict)
        and (int(opt_cal.get('fit_sample_count', opt_cal.get('sample_count')) or 0) >= 8 or bool(opt_cal.get('sniper_mode')) or bool(opt_cal.get('prior_fallback')))
    ):
        if sniper_mode:
            r1_chk = float(cand_dict.get('underlying_r1') or 0.0)
            is_bear_macro = bool(
                isinstance(macro_regime, dict)
                and (macro_regime.get('is_bearish') or str(macro_regime.get('regime') or '').upper().startswith('BEAR'))
            )
            is_bull_macro = bool(
                isinstance(macro_regime, dict)
                and (macro_regime.get('is_bullish') or str(macro_regime.get('regime') or '').upper().startswith('BULL'))
            )
            sim_mu_raw = cand_dict.get('sim_mu_eff')
            sim_mu_f = float(sim_mu_raw) if sim_mu_raw is not None else None
            strong_bull_mu = (sim_mu_f is not None and sim_mu_f >= 0.08)
            strong_bear_mu = (sim_mu_f is not None and sim_mu_f <= -0.04)
            macro_bear_ok = is_bear_macro and not strong_bull_mu
            macro_bull_ok = is_bull_macro and not strong_bear_mu
            if sh_align_override is not None:
                regime_aligned = bool(sh_align_override)
            else:
                regime_aligned = (
                    (kind_c == 'put' and (r1_chk <= -0.002 or net_c <= -0.20 or macro_bear_ok or (sim_mu_f is not None and sim_mu_f < 0.045)))
                    or (kind_c == 'call' and (r1_chk >= 0.002 or net_c >= 0.20 or macro_bull_ok or (sim_mu_f is not None and sim_mu_f > 0.045)))
                )
            cand_cal_in = dict(cand_dict)
            if regime_aligned and float(cand_cal_in.get('historical_replay_mean_pnl') or 0.0) < 0.0:
                cand_cal_in['historical_replay_mean_pnl'] = 0.0
            ev_debias_on = bool(s_cfg.get('sniper_ev_debias_enabled', False))
            eff_bid_cal = c_bid_px if ev_debias_on else (0.5 * (c_bid_px + entry_px_ref))
            eff_tp_mult_cal = 1.0 if ev_debias_on else 1.1133
            cal_ev_usd = float(
                predict_calibrated_option_ev(
                    cand_cal_in,
                    opt_cal,
                    live_bid=eff_bid_cal,
                    live_ask=entry_px_ref,
                    tp_mult=eff_tp_mult_cal,
                    quantity=1,
                    sniper_mode=True,
                    apply_bias_correction=ev_debias_on,
                )
            )
        else:
            cal_ev_usd = float(predict_calibrated_option_ev(cand_dict, opt_cal, quantity=1))
        ci_w = resolve_candidate_ci_directional_weight(cand_dict)
        if ci_w > 0.0 and 'ci_option_fair_value' in cand_dict and float(cand_dict['ci_option_fair_value']) > 0:
            ci_ev_val = (float(cand_dict['ci_option_fair_value']) - entry_px_ref) * 100.0 if sniper_mode else float(cand_dict.get('ci_option_ev_usd') or 0.0)
            ci_ev_blend_w = (0.35 if bool(s_cfg.get('mamba3_heavy_ci_enabled', True)) else 0.20) * ci_w
            cal_ev_usd = round((1.0 - ci_ev_blend_w) * cal_ev_usd + ci_ev_blend_w * ci_ev_val, 2)
    else:
        mc_fair_px = float(cand_dict.get('gpu_mc_price') or entry_px_ref)
        mc_gain_usd = (mc_fair_px - entry_px_ref) * 100.0
        sp_usd = max(0.0, (entry_px_ref - c_bid_px) * 100.0)
        ci_w = resolve_candidate_ci_directional_weight(cand_dict)
        ci_ev_val = (
            (float(cand_dict['ci_option_fair_value']) - entry_px_ref) * 100.0
            if (ci_w > 0.0 and 'ci_option_fair_value' in cand_dict and float(cand_dict['ci_option_fair_value']) > 0)
            else (float(cand_dict.get('ci_option_ev_usd') or 0.0) if ci_w > 0.0 else 0.0)
        )
        if sniper_mode:
            # Clean Sniper prior without double-spread tax (gpu_pathwise_ev & gpu_snell_ev already model
            # maker entry + bid exit); never leak legacy 1.1133 inflation when sniper_ev_debias_enabled=True!
            from .option_sim_tracker import compute_effective_stopping_ev
            ev_debias_fb = bool(s_cfg.get('sniper_ev_debias_enabled', False))
            fb_tp_mult = 1.0 if ev_debias_fb else 1.1133
            eff_stop_fb = compute_effective_stopping_ev(pw_ev_c, snell_ev_raw)
            base_sniper_ev = (0.90 * eff_stop_fb + 0.10 * mc_gain_usd) * fb_tp_mult
            cal_ev_usd = round((1.0 - 0.20 * ci_w) * base_sniper_ev + (0.20 * ci_w) * ci_ev_val, 2)
        else:
            # Legacy non-Sniper ridge fallback equation
            w_pw = 0.7826
            w_mc = 0.1450
            w_sp = 0.6207
            w0 = -0.1869
            w_ci = 0.20 * ci_w
            cal_ev_usd = round(w_pw * pw_ev_c + w_ci * ci_ev_val + w_mc * mc_gain_usd - w_sp * sp_usd + w0, 2)

    cal_ev_pos = round(cal_ev_usd * min_contracts, 2)
    cand_dict['calibrated_expected_ev_usd'] = cal_ev_usd
    cand_dict['calibrated_ev_usd'] = cal_ev_usd
    cand_dict['calibrated_position_ev_usd'] = cal_ev_pos
    cand_dict['calibrated_expected_return'] = round(cal_ev_pos / max(eff_outlay, 1.0), 4)
    if sniper_mode:
        sniper_hurdle = max(
            float(s_cfg.get('sniper_min_calibrated_ev_usd', 3.00)),
            round(float(s_cfg.get('sniper_min_calibrated_ev_outlay_frac', 0.010)) * eff_outlay, 2),
        )
        cal_ev_ok = bool(cal_ev_pos >= sniper_hurdle)
    else:
        # Feature F22 Gate 1: Calibrated Net EV >= +$8.00 floor
        cal_ev_ok = bool(cal_ev_usd >= 8.00)

    # Feature F22 Auxiliary Gate: Theoretical Fair Value Entry Limit Ceiling
    gpu_fair = float(cand_dict.get('gpu_mc_price') or 0.0)
    fair_v = gpu_fair if gpu_fair > 0.0 else entry_px_ref
    ci_has_weight_meta = any(
        cand_dict.get(k) is not None for k in ('ci_directional_weight', 'ci_brier_skill', 'ci_effective_weight')
    )
    ci_w_val = resolve_candidate_ci_directional_weight(cand_dict, default_when_untagged=1.0)
    ci_gate_active = (not ci_has_weight_meta) or (ci_w_val > 0.0)
    ci_fair = float(cand_dict.get('ci_option_fair_value') or 0.0) if 'ci_option_fair_value' in cand_dict else 0.0
    if ci_gate_active and ci_fair > 0.0:
        if sniper_mode and gpu_fair > 0.0:
            ci_blend = min(0.50, 0.35 * max(0.0, ci_w_val))
            fair_v = (1.0 - ci_blend) * gpu_fair + ci_blend * ci_fair
        else:
            fair_v = min(fair_v, ci_fair)
    fair_ceiling_ok = bool(entry_px_ref <= fair_v * 1.02)

    eligible_final = bool(
        sub_dollar_ok and
        tenor_ok and
        delta_ok and
        spread_ok and
        countertrend_ok and
        safe_haven_pre_ok and
        safe_haven_post_ok and
        exhaustion_ok and
        convexity_ok and
        maker_strict_ok and
        pop_ok and
        pw_ev_ok and
        cal_ev_ok and
        fair_ceiling_ok and
        cand_dict.get('liquidity_qualified', True) and
        cand_dict['cash_backed_fit'] and
        cand_dict['position_budget_fit'] and
        not cand_dict.get('cooldown_or_veto_blocked', False)
    )
    if sniper_mode:
        cand_dict['sniper_qualified'] = eligible_final
    return eligible_final


class OptionsWorker(Worker):
    role='options'
    eval_eligibility = staticmethod(eval_option_eligibility)

    def __init__(self, root, broker=None):
        super().__init__(root, broker=broker)
        self._cuda_cap_applied = False
        self._pricer = None
        self._chain_cache = {}
        self._instruments_cache = {}

    def _apply_cuda_memory_cap(self):
        """Applies `options_gpu_memory_fraction` (default 0.25) once on CUDA init to prevent WDDM VRAM contention."""
        try:
            import torch  # type: ignore
            if not isinstance(getattr(torch, '__version__', None), str):
                return 'cpu', None
            if torch.cuda.is_available():
                if not self._cuda_cap_applied:
                    frac = float(
                        self.cfg.get('options_gpu_memory_fraction', self.control.get('options_gpu_memory_fraction', 0.25))
                        or 0.25
                    )
                    frac = min(0.50, max(0.05, frac))
                    try:
                        torch.cuda.set_per_process_memory_fraction(frac)
                    except Exception as exc:
                        LOG.debug('OptionsWorker CUDA memory fraction cap skipped: %s', exc)
                    self._cuda_cap_applied = True
                return 'cuda:0', torch
            return 'cpu', torch
        except Exception:
            return 'cpu', None

    def _get_or_create_pricer(self):
        """Instantiates `GPUOptionsPricer` once per worker lifecycle after applying CUDA memory cap."""
        self._apply_cuda_memory_cap()
        if self._pricer is None:
            import sys
            camp_dir = str(self.root / 'Options_Trading_Campaign')
            if camp_dir not in sys.path:
                sys.path.append(camp_dir)
            from gpu_options_pricer import GPUOptionsPricer
            self._pricer = GPUOptionsPricer()
        return self._pricer

    def _maybe_build_opening_gap_playbook(
        self,
        *,
        is_session_open: bool,
        candidates: list,
        held_opt_cids: set,
        ci_signals_map: dict,
        sniper_active: bool = False,
        macro_regime: dict = None,
        behavioral_tilt_state: dict = None,
        osint_map: dict = None,
        now_dt=None,
        force: bool = False,
    ):
        """DS-1 + DS-7 off-hours hook: builds the 7-node Conditional Opening-Gap Snell Playbook
        in bounded <= 56-contract CUDA chunks under `cuda_gpu_burst_lock`, then compiles
        `next_session_battle_plan` into `control.db:state`."""
        from datetime import time as _dt_time
        from .downtime_playbook import (
            DEFAULT_GAP_NODES,
            assemble_opening_gap_playbook,
            build_opening_gap_grid_specs,
            compile_next_session_battle_plan,
            resolve_target_session_date,
        )

        if is_session_open and not force:
            return {'status': 'skipped_session_open'}

        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        if stop_flag.exists():
            return {'status': 'graceful_stop_flag'}

        now_utc = (
            now_dt.astimezone(timezone.utc)
            if (now_dt is not None and getattr(now_dt, 'tzinfo', None) is not None)
            else (now_dt.replace(tzinfo=timezone.utc) if now_dt is not None else datetime.now(timezone.utc))
        )
        now_ny = now_utc.astimezone(_NY_TZ)
        target_date = resolve_target_session_date(now_utc)
        playbook_enabled = bool(self.control.get('downtime_gap_playbook_enabled', True))
        battle_plan_enabled = bool(self.control.get('next_session_battle_plan_enabled', True))
        if not playbook_enabled and not battle_plan_enabled:
            return {'status': 'disabled'}

        existing_pb = (self.ledger.get('opening_gap_playbook') or {}) if hasattr(self.ledger, 'get') else {}
        dossiers_enabled_pb = bool(self.control.get('downtime_llm_dossiers_enabled', True))
        dossiers_state = (self.ledger.get('weekend_symbol_dossiers') or {}) if (dossiers_enabled_pb and hasattr(self.ledger, 'get')) else {}
        open_gap_dists = (self.ledger.get('ci_open_gap_distributions') or {}) if hasattr(self.ledger, 'get') else {}

        refresh_s = max(60.0, float(self.control.get('downtime_gap_playbook_refresh_seconds', 1800) or 1800))
        pb_age_s = float('inf')
        pb_gen_ny = None
        if isinstance(existing_pb, dict) and existing_pb.get('generated_at'):
            try:
                pb_gen_dt = parse_timestamp(str(existing_pb['generated_at']))
                pb_age_s = max(0.0, (now_utc - pb_gen_dt).total_seconds())
                pb_gen_ny = pb_gen_dt.astimezone(_NY_TZ)
            except Exception:
                pb_age_s = float('inf')

        in_premarket_refresh = bool(
            now_ny.date().isoformat() == target_date
            and _dt_time(8, 30) <= now_ny.time() < _dt_time(9, 15)
            and (pb_gen_ny is None or pb_gen_ny.date().isoformat() != target_date or pb_gen_ny.time() < _dt_time(8, 30))
        )
        fresh_dossier_trigger = False
        if isinstance(dossiers_state, dict) and pb_age_s >= 180.0:
            # P2-11: Trigger ONLY on actual content change (`last_content_changed_at`), not no-op cycle `updated_at`
            doss_change_ts = (
                dossiers_state.get('last_content_changed_at')
                if 'last_content_changed_at' in dossiers_state
                else dossiers_state.get('updated_at')
            )
            if doss_change_ts:
                try:
                    doss_dt = parse_timestamp(str(doss_change_ts))
                    if not existing_pb.get('generated_at') or doss_dt > parse_timestamp(str(existing_pb['generated_at'])):
                        fresh_dossier_trigger = True
                except Exception:
                    fresh_dossier_trigger = False

        need_rebuild = bool(
            playbook_enabled
            and (
                force
                or not isinstance(existing_pb, dict)
                or not existing_pb.get('contracts')
                or str(existing_pb.get('target_session_date') or '')[:10] != target_date
                or pb_age_s >= refresh_s
                or in_premarket_refresh
                or fresh_dossier_trigger
            )
        )

        built_pb = False
        pb_contracts_n = int(existing_pb.get('contract_count') or len((existing_pb.get('contracts') or {}))) if isinstance(existing_pb, dict) else 0
        pb_error = None

        if need_rebuild and candidates:
            max_contracts = max(1, min(24, int(self.control.get('downtime_gap_playbook_max_contracts', 16) or 16)))
            pb_macro = macro_regime if isinstance(macro_regime, dict) else ((self.ledger.get('macro_regime') or {}) if hasattr(self.ledger, 'get') else {})
            pb_tilt = behavioral_tilt_state if isinstance(behavioral_tilt_state, dict) else ((self.ledger.get('behavioral_tilt_state') or {}) if hasattr(self.ledger, 'get') else {})
            grid_specs = build_opening_gap_grid_specs(
                candidates,
                gap_nodes=DEFAULT_GAP_NODES,
                max_contracts=max_contracts,
                held_contract_ids=held_opt_cids,
                dossiers=dossiers_state,
                ci_signals_map=ci_signals_map,
                macro_regime=pb_macro,
                behavioral_tilt_state=pb_tilt,
                osint_map=osint_map,
                risk_free_rate=0.045,
                now_dt=now_utc,
                target_session_date=target_date,
            )
            if grid_specs:
                pricer = self._get_or_create_pricer()
                sim_tp_pct = 0.35 if sniper_active else 0.30
                chunk_size = 56
                batch_results = []
                aborted = False
                for off in range(0, len(grid_specs), chunk_size):
                    if stop_flag.exists():
                        aborted = True
                        pb_error = 'graceful_stop_flag'
                        break
                    chunk = grid_specs[off:off + chunk_size]
                    with cuda_gpu_burst_lock(self.root, timeout=30.0, caller='options_gap_playbook') as lock_ok:
                        pricer_on_cuda = str(getattr(pricer, 'device', '')).lower().startswith('cuda')
                        if not lock_ok and pricer_on_cuda:
                            aborted = True
                            pb_error = 'cuda_gpu_burst_lock_timeout'
                            break
                        try:
                            chunk_res = pricer.price_contracts_batched(
                                chunk,
                                paths=65_536,
                                steps=64,
                                risk_free_rate=0.045,
                                tp_pct=sim_tp_pct,
                                sl_pct=0.25,
                            )
                        except RuntimeError as exc_rt:
                            if 'PyTorch' in str(exc_rt):
                                aborted = True
                                pb_error = 'torch_unavailable'
                                break
                            chunk_res = pricer.price_contracts_batched(
                                chunk,
                                paths=16_384,
                                steps=32,
                                risk_free_rate=0.045,
                                tp_pct=sim_tp_pct,
                                sl_pct=0.25,
                            )
                        try:
                            import sys as _sys_pb
                            _t_pb = _sys_pb.modules.get('torch')
                            if _t_pb is not None and isinstance(getattr(_t_pb, '__version__', None), str) and _t_pb.cuda.is_available():
                                _t_pb.cuda.empty_cache()
                        except Exception:
                            pass
                    if not isinstance(chunk_res, list) or len(chunk_res) != len(chunk):
                        aborted = True
                        pb_error = 'chunk_result_mismatch'
                        break
                    batch_results.extend(chunk_res)
                    if off + chunk_size < len(grid_specs):
                        time.sleep(0.05)

                if not aborted and len(batch_results) == len(grid_specs):
                    playbook = assemble_opening_gap_playbook(
                        grid_specs,
                        batch_results,
                        target_session_date=target_date,
                        open_gap_dists=open_gap_dists,
                        dossiers=dossiers_state,
                        generated_at=now_utc.isoformat(),
                    )
                    self.ledger.set('opening_gap_playbook', playbook)
                    built_pb = True
                    pb_contracts_n = int(playbook.get('contract_count') or 0)

        bp_compiled = False
        bp_ready = False
        if battle_plan_enabled:
            existing_bp = (self.ledger.get('next_session_battle_plan') or {}) if hasattr(self.ledger, 'get') else {}
            bp_age_s = float('inf')
            if isinstance(existing_bp, dict) and existing_bp.get('generated_at'):
                try:
                    bp_age_s = max(0.0, (now_utc - parse_timestamp(str(existing_bp['generated_at']))).total_seconds())
                except Exception:
                    bp_age_s = float('inf')
            want_premarket = bool(
                now_ny.date().isoformat() == target_date
                and _dt_time(6, 45) <= now_ny.time() < _dt_time(9, 30)
            )
            need_bp = bool(
                built_pb
                or force
                or not isinstance(existing_bp, dict)
                or not existing_bp.get('generated_at')
                or str(existing_bp.get('target_session_date') or '')[:10] != target_date
                or (want_premarket and not bool(existing_bp.get('premarket_ready')))
                or bp_age_s >= 300.0
            )
            if need_bp:
                battle_plan = compile_next_session_battle_plan(
                    self.ledger,
                    self.root / 'database/trading_memory.db',
                    self.root / 'database/discovery.db',
                    self.control,
                    now_dt=now_utc,
                )
                self.ledger.set('next_session_battle_plan', battle_plan)
                bp_compiled = True
                bp_ready = bool(battle_plan.get('premarket_ready'))
            else:
                bp_ready = bool(existing_bp.get('premarket_ready'))

        return {
            'status': 'ok' if not pb_error else pb_error,
            'target_session_date': target_date,
            'built_playbook': built_pb,
            'playbook_contracts': pb_contracts_n,
            'battle_plan_compiled': bp_compiled,
            'premarket_ready': bp_ready,
        }

    def cycle(self):
        t_cycle_start = time.perf_counter()
        phase_timings_ms = {}
        ranked=self.store.ranked(self.cfg['max_ranked_symbols'])
        acct_snapshot = self.ledger.get('account',{}) or {}
        held=list((acct_snapshot.get('positions',{}) or {}).keys())
        held_opt_raw = acct_snapshot.get('option_positions') or {}
        held_opt_cids = set(held_opt_raw.keys()) if isinstance(held_opt_raw, dict) else set()
        held_opt_syms = [
            str(op.get('symbol')) for op in (held_opt_raw.values() if isinstance(held_opt_raw, dict) else held_opt_raw)
            if isinstance(op, dict) and op.get('symbol') and float(op.get('quantity') or 0.0) > 0
        ]
        held_opt_syms_set = set(held_opt_syms)
        option_active=[r['symbol'] for r in ranked if 'unusual_options' in r.get('sources',[])]
        bearish_movers=[r['symbol'] for r in ranked if 'negative_movers' in r.get('sources',[])]
        opt_core_cfg = list(self.control.get('options_core_universe') or [])
        is_opt_centric_w = bool(self.control.get('options_centric_mode'))
        if is_opt_centric_w and opt_core_cfg:
            # Strictly restrict core pool to options_core_universe + held option underlyings
            core_liquid = list(dict.fromkeys(held_opt_syms + opt_core_cfg))
        else:
            core_liquid = list(dict.fromkeys(opt_core_cfg+['SOFI','NVO','PLTR','NVDA','DIS','LW','STZ','HOOD','PEP','UBER','CCL','VZ','FAST','MAT','NU','APLD','NFLX','CRWD','PFE','SMR','OKLO','KDP','SPY','QQQ']+self.control.get('symbols', [])+held+held_opt_syms))
        core_set = set(core_liquid)
        option_active_set = set(option_active)
        bearish_cat_syms=[]
        bullish_cat_syms=[]
        cat_net_map={}
        breaking_cat_syms = []
        cat_min_age_h = {}
        try:
            now_cat_dt = datetime.now(timezone.utc)
            now_iso = now_cat_dt.isoformat()
            cutoff_cat = (now_cat_dt - timedelta(hours=24)).isoformat()
            cat_half_life_hrs = 4.0
            ln2 = math.log(2.0)
            from .discovery_store import catalyst_kind_weight
            with self.store.connect() as c:
                raw_cat_rows = c.execute(
                    "SELECT c1.symbol, c1.direction, c1.score, c1.observed_at, COALESCE(json_extract(c1.payload, '$.article_id'), c1.id) AS art_key, c1.kind "
                    "FROM catalysts c1 WHERE c1.observed_at >= ? AND ABS(c1.direction) > 0.01 AND (c1.expires_at IS NULL OR c1.expires_at = '' OR c1.expires_at >= ?) "
                    "AND NOT (c1.id LIKE 'news:%' AND EXISTS (SELECT 1 FROM catalysts c2 WHERE c2.id = 'llm:' || substr(c1.id, 6)))",
                    (cutoff_cat, now_iso)
                ).fetchall()
                by_sym_cats = {}
                for r_sym, r_dir, r_sc, r_obs, r_akey, r_kind in raw_cat_rows:
                    if not r_sym:
                        continue
                    s_str = str(r_sym)
                    age_h = 0.0
                    if r_obs:
                        try:
                            age_h = max(0.0, (now_cat_dt - parse_timestamp(str(r_obs))).total_seconds() / 3600.0)
                        except Exception:
                            age_h = 0.0
                    if s_str not in cat_min_age_h or age_h < cat_min_age_h[s_str]:
                        cat_min_age_h[s_str] = age_h
                    # Exponential recency half-life (~4h) + empirically calibrated kind reliability weight
                    rec_w = math.exp(-ln2 * age_h / cat_half_life_hrs)
                    kw = catalyst_kind_weight(r_kind)
                    val_w = float(r_dir or 0.0) * float(r_sc or 0.0) * rec_w * kw
                    entry = by_sym_cats.setdefault(s_str, {'signed_sum': 0.0, 'abs_sum': 0.0, 'weight_sum': 0.0, 'count': 0, 'max_score': 0.0, 'arts': set()})
                    entry['signed_sum'] += val_w
                    entry['abs_sum'] += abs(val_w)
                    entry['weight_sum'] += rec_w * kw
                    entry['count'] += 1
                    entry['max_score'] = max(entry['max_score'], float(r_sc or 0.0) * rec_w * kw)
                    if r_akey:
                        entry['arts'].add(str(r_akey))
                cat_agg = []
                for s_str, ent in by_sym_cats.items():
                    eff_w_denom = max(1.0, float(ent.get('weight_sum') or 0.0))
                    mean_signed = ent['signed_sum'] / eff_w_denom
                    consensus = abs(ent['signed_sum']) / max(0.01, ent['abs_sum'])
                    art_mult = min(1.6, 0.85 + 0.15 * max(1, len(ent['arts'])))
                    net_f = mean_signed * consensus * art_mult
                    cat_net_map[s_str] = net_f
                    cat_agg.append((ent['max_score'], s_str, net_f))
                cat_agg.sort(reverse=True)

                for _, s_str, net_f in cat_agg:
                    if cat_min_age_h.get(s_str, 99.0) <= 0.50 and abs(net_f) >= 0.45:
                        breaking_cat_syms.append(s_str)

                liquid_bar_syms = set()
                # Targeted primary-key index lookups instead of a full 2.11M-row bars table scan
                if not (is_opt_centric_w and opt_core_cfg):
                    bar_check_syms = (set(by_sym_cats.keys()) | set(bearish_movers[:8]) | set(held)) - core_set - option_active_set
                    for b_sym in bar_check_syms:
                        try:
                            b_row = c.execute(
                                "SELECT close, volume FROM bars WHERE symbol = ? ORDER BY as_of DESC LIMIT 1",
                                (b_sym,),
                            ).fetchone()
                            if b_row and float(b_row[0] or 0.0) >= 5.0 and float(b_row[0] or 0.0) * float(b_row[1] or 0.0) >= 5_000_000.0:
                                liquid_bar_syms.add(b_sym)
                        except Exception as exc_liq:
                            LOG.debug('options_worker liquidity bar check skipped for %s: %s', b_sym, exc_liq)
                for _, s_str, net_f in cat_agg:
                    is_liq_sym = (s_str in core_set) if (is_opt_centric_w and opt_core_cfg) else (s_str in core_set or s_str in option_active_set or s_str in liquid_bar_syms)
                    if is_liq_sym and net_f <= -0.25 and len(bearish_cat_syms) < 10:
                        bearish_cat_syms.append(s_str)
                    elif is_liq_sym and net_f >= 0.25 and len(bullish_cat_syms) < 10:
                        bullish_cat_syms.append(s_str)
        except Exception as exc_cat_w:
            LOG.warning('options_worker catalyst ranking failed: %s', exc_cat_w)
        if is_opt_centric_w and opt_core_cfg:
            base_prio = list(dict.fromkeys(opt_core_cfg))
        else:
            base_prio = list(dict.fromkeys(['SOFI','PLTR','NVDA','AMD','BAC','ORCL','HOOD','IWM','XLF','XLE','GLD','SLV','IBIT','MU','COIN','UBER','DIS','NVO','NFLX','AAPL','MSFT','AMZN','META','GOOGL','AVGO','SPY','QQQ','APLD','SMR','OKLO','CCL','NU','PFE','CRWD','FAST','VZ','PEP']+opt_core_cfg))
        macro_reg_w = self.ledger.get('macro_regime') or {}
        mom_feats_w = self.ledger.get('momentum_features') or {}
        spy_f_w = ((mom_feats_w.get('SPY') or {}).get('features') or [])
        qqq_f_w = ((mom_feats_w.get('QQQ') or {}).get('features') or [])
        is_bull_rev_scan = bool(isinstance(macro_reg_w, dict) and macro_reg_w.get('intraday_bull_reversal'))
        is_bear_scan = bool(
            not is_bull_rev_scan and (
                (isinstance(macro_reg_w, dict) and (macro_reg_w.get('is_bearish') or macro_reg_w.get('regime') == 'BEAR_DEFENSIVE'))
                or (len(spy_f_w) >= 1 and float(spy_f_w[0] or 0.0) <= -0.012)
                or (len(qqq_f_w) >= 1 and float(qqq_f_w[0] or 0.0) <= -0.015)
            )
        )
        is_bull_scan = bool(
            not is_bear_scan and (
                is_bull_rev_scan
                or (isinstance(macro_reg_w, dict) and (macro_reg_w.get('is_bullish') or macro_reg_w.get('regime') == 'BULL_EXPANSION'))
                or (len(spy_f_w) >= 1 and float(spy_f_w[0] or 0.0) >= 0.012)
                or (len(qqq_f_w) >= 1 and float(qqq_f_w[0] or 0.0) >= 0.015)
            )
        )
        sh_scan_syms = resolve_safe_haven_symbols(self.control)
        skip_safe_haven_syms = (
            {
                s for s in sh_scan_syms
                if s not in held_opt_syms_set and abs(float(cat_net_map.get(s, 0.0))) < 0.65
            }
            if (is_opt_centric_w and not is_bear_scan)
            else set()
        )
        weak_held_syms = [
            s for s in held
            if len((mom_feats_w.get(s) or {}).get('features') or []) >= 1
            and float(((mom_feats_w.get(s) or {}).get('features') or [0.0])[0] or 0.0) <= -0.010
        ]
        pinned_held = list(dict.fromkeys(held_opt_syms))
        pinned_breaking_core = [
            s for s in breaking_cat_syms
            if s in core_set and s not in pinned_held and s not in skip_safe_haven_syms
        ][:3]
        breaking_noncore_syms = [s for s in breaking_cat_syms if s not in core_set and s not in held_opt_syms_set]
        if is_opt_centric_w and opt_core_cfg:
            # Stop non-core discovery tickers from hijacking scan slots in options_centric_mode;
            # skip low-IV safe-haven TLT chain fetches outside BEAR_DEFENSIVE
            if is_bear_scan:
                cat_front = [s for s in (bearish_cat_syms[:8] + bullish_cat_syms[:4]) if s in core_set and s not in skip_safe_haven_syms]
            elif is_bull_scan:
                cat_front = [s for s in (bullish_cat_syms[:8] + bearish_cat_syms[:4]) if s in core_set and s not in skip_safe_haven_syms]
            else:
                cat_front = [s for s in (bullish_cat_syms[:6] + bearish_cat_syms[:6]) if s in core_set and s not in skip_safe_haven_syms]
            priority_liquid = [s for s in dict.fromkeys(cat_front + base_prio) if s not in skip_safe_haven_syms]
            names = [s for s in dict.fromkeys(core_liquid) if s not in skip_safe_haven_syms]
        else:
            if is_bear_scan:
                cat_front = ['SPY', 'QQQ'] + bearish_cat_syms[:8] + bearish_movers[:4] + weak_held_syms[:4] + bullish_cat_syms[:4]
            elif is_bull_scan:
                cat_front = ['SPY', 'QQQ'] + bullish_cat_syms[:8] + bearish_cat_syms[:4] + weak_held_syms[:2]
            else:
                cat_front = bullish_cat_syms[:6] + bearish_cat_syms[:6] + weak_held_syms[:2]
            priority_liquid=list(dict.fromkeys([s for s in cat_front if s in core_set or s in option_active_set or s in liquid_bar_syms] + base_prio))
            names=list(dict.fromkeys(core_liquid+bearish_cat_syms[:8]+bullish_cat_syms[:8]+bearish_movers[:6]+option_active[:12]))
        batch_n=int(self.cfg.get('option_batch_underlyings', 8))
        prio_n=max(2, batch_n // 2)
        prio_cursor=int(self.store.get('options_priority_cursor', 0) or 0)
        prio_sel=[priority_liquid[(prio_cursor+i)%len(priority_liquid)] for i in range(min(prio_n, len(priority_liquid)))] if priority_liquid else []
        self.store.set('options_priority_cursor', prio_cursor + len(prio_sel))
        rot_sel=self.rotation(names, batch_n)
        # Pin breaking catalysts (age <= 30m, |cat_net| >= 0.45) outside options_priority_cursor rotation!
        selected_core=list(dict.fromkeys(pinned_held + pinned_breaking_core + prio_sel + rot_sel))[:max(batch_n, len(pinned_held) + len(pinned_breaking_core))]
        universe={r['symbol']:r for r in self.store.universe()}
        today=datetime.now(_NY_TZ).date()
        # 24h option_research illiquidity blacklist: exclude DV/FBIZ-style illiquid chains (max_oi < 250 or min_spread > 0.12)
        illiquid_blacklist = set()
        try:
            cutoff_bl_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            sym_liq_stats = {}
            with self.store.connect() as c_bl:
                for p_bl_raw, in c_bl.execute(
                    "SELECT payload FROM option_research WHERE updated_at >= ? AND payload IS NOT NULL AND payload != ''",
                    (cutoff_bl_24h,),
                ).fetchall():
                    if not p_bl_raw:
                        continue
                    try:
                        p_bl = json.loads(p_bl_raw)
                    except Exception:
                        continue
                    if not isinstance(p_bl, dict):
                        continue
                    s_bl = str(p_bl.get('symbol') or '').strip().upper()
                    if not s_bl or s_bl in core_set or s_bl in held_opt_syms_set:
                        continue
                    oi_bl = float(finite(p_bl.get('open_interest'), 0.0) or 0.0)
                    sp_bl = float(finite(p_bl.get('spread_fraction'), 1.0) or 1.0)
                    st_bl = sym_liq_stats.setdefault(s_bl, {'max_oi': 0.0, 'min_spread': 1.0, 'count': 0})
                    st_bl['max_oi'] = max(st_bl['max_oi'], oi_bl)
                    if sp_bl > 0.0:
                        st_bl['min_spread'] = min(st_bl['min_spread'], sp_bl)
                    st_bl['count'] += 1
            for s_bl, st_bl in sym_liq_stats.items():
                if st_bl['count'] >= 1 and (st_bl['max_oi'] < 250.0 or st_bl['min_spread'] > 0.12):
                    illiquid_blacklist.add(s_bl)
        except Exception:
            illiquid_blacklist = set()
        from .calendar import get_effective_min_dte as _dyn_eff_min_dte
        _base_min_dte_dyn = int(self.control.get('tenor_min_dte', 7) or 7)
        is_holiday_week_scan = bool(_dyn_eff_min_dte(_base_min_dte_dyn, config=self.control, ref_date=today) > _base_min_dte_dyn)
        raw_dyn_slots = self.control.get('dynamic_discovery_option_slots', 3)
        dyn_slots = max(0, int(3 if raw_dyn_slots is None else raw_dyn_slots))
        earnings_risk_map = (self.ledger.get('earnings_risk_map') or {}) if hasattr(self.ledger, 'get') else {}
        earnings_iv_crush_map = {}
        if bool(self.control.get('earnings_iv_crush_surface_enabled', True)) and hasattr(self.ledger, 'get'):
            _raw_ivc_surf = self.ledger.get('earnings_iv_crush_surface') or {}
            if isinstance(_raw_ivc_surf, dict):
                _ivc_inner = _raw_ivc_surf.get('symbols') if isinstance(_raw_ivc_surf.get('symbols'), dict) else _raw_ivc_surf
                if isinstance(_ivc_inner, dict):
                    earnings_iv_crush_map = {str(k).strip().upper(): v for k, v in _ivc_inner.items() if isinstance(v, dict)}
        physics_map_init = dict(((self.ledger.get('econophysics_signals') or {}).get('signals') or {})) if hasattr(self.ledger, 'get') else {}
        # Preload fresh (72h) OSINT radar signals BEFORE dynamic discovery so high-conviction Form-4 /
        # USAspending catalysts boost slot selection and adverse 8-K vetoes (osint_risk_veto=1) are excluded early.
        try:
            import sqlite3 as _sq_os0
            from contextlib import closing as _cl_os0
            _mem_os0 = self.root / 'database/trading_memory.db'
            if _mem_os0.exists():
                _now_os0 = datetime.now(timezone.utc)
                with _cl_os0(_sq_os0.connect(f'file:{_mem_os0.as_posix()}?mode=ro', uri=True, timeout=10.0)) as _co0:
                    _co0.execute('PRAGMA busy_timeout=10000;')
                    if _co0.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='osint_radar_signals'").fetchone():
                        for _osym, _obias, _oconf, _oveto, _ots in _co0.execute(
                            "SELECT symbol, composite_bias, confidence, risk_veto, COALESCE(timestamp, updated_at, '') "
                            "FROM osint_radar_signals ORDER BY id DESC LIMIT 500"
                        ).fetchall():
                            if not _osym or not _ots:
                                continue
                            try:
                                if (_now_os0 - parse_timestamp(str(_ots).replace(' ', 'T'))).total_seconds() > 72.0 * 3600.0:
                                    continue
                            except Exception:
                                continue
                            _su0 = str(_osym).strip().upper()
                            _d0 = physics_map_init.setdefault(_su0, {})
                            if 'osint_bias' not in _d0:
                                _d0['osint_bias'] = round(float(_obias or 0.0), 4)
                                _d0['osint_confidence'] = round(float(_oconf or 0.5), 4)
                                _d0['osint_risk_veto'] = bool(int(_oveto or 0))
        except Exception:
            pass
        disc_cands_state = self.ledger.get('discovery_candidates') if hasattr(self.ledger, 'get') else None
        disc_health_state = self.ledger.get('discover_health') if hasattr(self.ledger, 'get') else None
        news_cats_state = self.ledger.get('news_catalysts') if hasattr(self.ledger, 'get') else None
        dyn_syms = select_dynamic_discovery_option_symbols(
            discovery_candidates=disc_cands_state,
            discover_health=disc_health_state,
            core_universe=opt_core_cfg if opt_core_cfg else core_liquid,
            held_symbols=pinned_held,
            macro_regime=macro_reg_w,
            momentum_features=mom_feats_w,
            cat_net_map=cat_net_map,
            news_catalysts=news_cats_state,
            physics_map=physics_map_init,
            universe_map=universe,
            earnings_risk_map=earnings_risk_map,
            illiquid_blacklist=illiquid_blacklist,
            breaking_catalyst_symbols=breaking_noncore_syms,
            max_slots=dyn_slots,
            is_holiday_week=is_holiday_week_scan,
        )
        if bool(self.control.get('pattern_shape_autonomy_enabled', False)):
            try:
                from .pattern_shape_engine import scan_pattern_shape_signals as _scan_ps_dyn
                _ps_dyn_res = _scan_ps_dyn(self.root / 'database/discovery.db', config=self.control)
                _ps_added = 0
                for _ps_c in (_ps_dyn_res.get('equity_candidates') or []):
                    _ps_s = str(_ps_c.get('symbol') or '').strip().upper()
                    _ps_sp = float(_ps_c.get('spot') or 0.0)
                    if (
                        _ps_s
                        and 5.0 <= _ps_sp <= 180.0
                        and _ps_s not in core_set
                        and _ps_s not in dyn_syms
                        and _ps_s not in illiquid_blacklist
                    ):
                        dyn_syms.append(_ps_s)
                        _ps_added += 1
                        if _ps_added >= 4:
                            break
            except Exception as _exc_ps_dyn:
                LOG.debug('options_worker pattern_shape dynamic slot injection skipped: %s', _exc_ps_dyn)
            # Also inject up to 4 top high-conviction Clairvoyant Oracle option matches (affordable spot $5..$220)
            oracle_match_map = {}
            _ora_db = self.root / 'database' / 'clairvoyant_oracle.sqlite'
            if _ora_db.is_file():
                try:
                    import sqlite3 as _sq_ora
                    from contextlib import closing as _cl_ora
                    with _cl_ora(_sq_ora.connect(f'file:{_ora_db.as_posix()}?mode=ro', uri=True, timeout=3.0)) as _oc:
                        _ora_rows = _oc.execute(
                            """
                            SELECT symbol, origin_spot, MAX(oracle_conviction), side, instrument
                            FROM oracle_live_matches
                            WHERE outcome_status = 'pending'
                              AND as_of_date = (
                                  SELECT MAX(as_of_date) FROM oracle_live_matches WHERE outcome_status = 'pending'
                              )
                              AND oracle_conviction >= 2.0
                              AND instrument IN ('call', 'put')
                            GROUP BY symbol, side
                            ORDER BY MAX(oracle_conviction) DESC
                            LIMIT 25
                            """
                        ).fetchall()
                    _ora_added = 0
                    for _osym, _osp, _oconv, _oside, _oinst in _ora_rows:
                        _osu = str(_osym or '').strip().upper()
                        _ospf = float(_osp or 0.0)
                        _ocf = float(_oconv or 0.0)
                        if _osu and (_osu not in oracle_match_map or _ocf > oracle_match_map[_osu]['oracle_conviction']):
                            oracle_match_map[_osu] = {
                                'oracle_conviction': round(_ocf, 4),
                                'oracle_side': str(_oside or 'long').strip().lower(),
                                'oracle_instrument': str(_oinst or 'call').strip().lower(),
                            }
                        if (
                            _osu
                            and _ocf >= 2.2
                            and 5.0 <= _ospf <= 220.0
                            and _osu not in core_set
                            and _osu not in dyn_syms
                            and _osu not in illiquid_blacklist
                            and _ora_added < 4
                        ):
                            dyn_syms.append(_osu)
                            _ora_added += 1
                except Exception as _exc_ora_dyn:
                    LOG.debug('options_worker clairvoyant_oracle slot injection skipped: %s', _exc_ora_dyn)
        else:
            oracle_match_map = {}
        dyn_syms_set = set(dyn_syms)
        active_scan_set = core_set | dyn_syms_set
        selected = list(dict.fromkeys(selected_core + [s for s in dyn_syms if s not in set(selected_core)]))
        div_yield_map={}
        div_meta_map={}
        for u_sym, u_row in universe.items():
            u_fund = ((u_row.get('payload') or {}).get('fundamentals') or {}) if isinstance(u_row, dict) else {}
            if isinstance(u_fund, dict):
                raw_dy = finite(u_fund.get('dividend_yield'))
                q_dec = min(0.15, max(0.0, (raw_dy or 0.0) / 100.0)) if (raw_dy is not None and raw_dy > 0.0) else 0.0
                div_yield_map[u_sym] = q_dec
                div_meta_map[u_sym] = {
                    'dividend_yield': round(q_dec, 6),
                    'ex_dividend_date': str(u_fund.get('ex_dividend_date') or '')[:10] or None,
                    'dividend_per_share': float(finite(u_fund.get('dividend_per_share')) or 0.0),
                }
        errors={};evaluated=0;qualified=0;rejected={};reports=[];surface_inputs=[]
        from .calendar import market_session
        sess = market_session()
        is_session_open = sess.get('open', False)
        quote_max_age = min(int(self.cfg.get('option_quote_max_age_seconds', 300)), 300) if is_session_open else 7 * 86400
        acct_state = self.ledger.get('account',{}) or {}
        bp = max(float(acct_state.get('buying_power',0)), 0.0)
        cash_v = max(float(acct_state.get('cash', bp)), 0.0)
        eq = max(float(acct_state.get('equity',0)), 0.0)
        unsettled = max(float(acct_state.get('unsettled_funds',0)), 0.0)
        is_lim_margin = bool(acct_state.get('limited_margin')) or str(acct_state.get('account_type','')) == 'limited_margin'
        uncredited_unsettled = max(0.0, min(unsettled, cash_v - bp))
        prod_root = Path(__file__).resolve().parent.parent
        is_prod_ws = False
        try:
            is_prod_ws = (self.root / 'database/control.db').resolve() == (prod_root / 'database/control.db').resolve()
        except Exception:
            is_prod_ws = False
        sniper_active = bool(self.control.get('sniper_options_calibration')) and (
            is_prod_ws or bool(self.control.get('force_sniper_in_tests'))
        )
        dyn_prof = acct_state.get('dynamic_options_profile') or {}
        min_pad_usd = float(
            self.control.get('cash_floor_usd', self.control.get('options_continuation_padding_usd', 1000.0))
            if sniper_active
            else self.control.get('options_continuation_padding_usd', 1000.0)
        )
        pad_frac = float(
            self.control.get('cash_floor_nav_fraction', 0.30)
            if sniper_active
            else self.control.get('options_continuation_padding_fraction', 1.0 / 3.0)
        )
        eff_padding = round(max(min_pad_usd, eq * pad_frac), 2)
        real_liq = float(acct_state.get('real_liquidatable_assets') or dyn_prof.get('real_liquidatable_assets') or max(0.0, eq - float(acct_state.get('options_value') or 0.0)))
        hard_liq_cap = float(acct_state.get('hard_options_liquidation_cap') or dyn_prof.get('hard_liquidation_cap') or max(0.0, min(eq - eff_padding, real_liq - eff_padding)))
        base_opt_frac = float(self.control.get('option_risk_fraction', self.control.get('pilot_risk_fraction', 0.075)))
        dyn_per_opt = float(dyn_prof.get('per_opt_budget') or (eq * base_opt_frac))
        std_candidate_budget = round(min(hard_liq_cap * 0.65, max(dyn_per_opt * 1.02, eq * base_opt_frac)), 2) if hard_liq_cap > 0 else 0.0
        max_candidate_budget = round(min(hard_liq_cap * 0.65, max(dyn_per_opt * 1.25, eq * base_opt_frac)), 2) if hard_liq_cap > 0 else 0.0
        if sniper_active and hard_liq_cap > 0:
            sniper_max_frac = max(
                float(self.control.get('option_risk_max_fraction', 0.12)),
                float(self.control.get('apex_option_risk_max_fraction', 0.14)),
            )
            std_candidate_budget = round(min(hard_liq_cap * 0.65, max(std_candidate_budget, eq * sniper_max_frac)), 2)
            max_candidate_budget = round(min(hard_liq_cap * 0.65, max(max_candidate_budget, eq * sniper_max_frac)), 2)
        research_bp = max(bp + uncredited_unsettled, min(max_candidate_budget, max(400.0, hard_liq_cap * 0.45))) if is_lim_margin else bp
        physics_map = dict(physics_map_init)
        try:
            import sqlite3
            from contextlib import closing
            mem_db_p = self.root / 'database/trading_memory.db'
            if mem_db_p.exists():
                now_phys_utc = datetime.now(timezone.utc)
                def _is_fresh_72h(ts_raw):
                    if not ts_raw:
                        return False
                    try:
                        ts_dt = parse_timestamp(str(ts_raw).replace(' ', 'T'))
                        return (now_phys_utc - ts_dt).total_seconds() <= 72.0 * 3600.0
                    except Exception:
                        return False
                with closing(sqlite3.connect(f'file:{mem_db_p.as_posix()}?mode=ro', uri=True, timeout=15.0)) as pconn:
                    pconn.execute('PRAGMA busy_timeout=15000;')
                    ptables = {r[0] for r in pconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    if 'qlab_deep_surrogates' in ptables:
                        ds_cols = {r[1] for r in pconn.execute("PRAGMA table_info(qlab_deep_surrogates)").fetchall()}
                        ds_ts_col = next((c for c in ('updated_at', 'observed_at', 'as_of') if c in ds_cols), None)
                        if ds_ts_col:
                            for psym, pfp, pts in pconn.execute(f"SELECT symbol, fokker_planck_PINN_drift, {ds_ts_col} FROM qlab_deep_surrogates").fetchall():
                                if psym and _is_fresh_72h(pts):
                                    physics_map.setdefault(str(psym), {})['fokker_planck_pinn_drift'] = float(pfp or 0.0)
                        else:
                            for psym, pfp in pconn.execute("SELECT symbol, fokker_planck_PINN_drift FROM qlab_deep_surrogates").fetchall():
                                if psym:
                                    physics_map.setdefault(str(psym), {})['fokker_planck_pinn_drift'] = float(pfp or 0.0)
                    if 'qlab_advanced_physics' in ptables:
                        ap_cols = {r[1] for r in pconn.execute("PRAGMA table_info(qlab_advanced_physics)").fetchall()}
                        ap_ts_col = next((c for c in ('updated_at', 'observed_at', 'as_of') if c in ap_cols), None)
                        has_hurst_ap = 'rough_hurst_h' in ap_cols
                        has_rvh_ap = 'rough_vol_hurst' in ap_cols
                        has_ising_ap = 'ising_regime' in ap_cols
                        sel_ap = "symbol, rbergomi_vol_burst_prob, quantum_tunnel_prob"
                        sel_ap += ", rough_hurst_h" if has_hurst_ap else ", NULL"
                        sel_ap += ", ising_regime" if has_ising_ap else ", NULL"
                        sel_ap += ", rough_vol_hurst" if has_rvh_ap else ", NULL"
                        if ap_ts_col:
                            for psym, prb, pqt, phurst, pising, prvh, pts in pconn.execute(f"SELECT {sel_ap}, {ap_ts_col} FROM qlab_advanced_physics").fetchall():
                                if psym and _is_fresh_72h(pts):
                                    d_p = physics_map.setdefault(str(psym), {})
                                    d_p['rbergomi_vol_burst_prob'] = float(prb or 0.0)
                                    d_p['quantum_tunnel_prob'] = float(pqt or 0.0)
                                    if prvh is not None:
                                        d_p['rough_vol_hurst'] = float(prvh)
                                    if phurst is not None:
                                        d_p['rough_hurst_h'] = float(phurst)
                                        d_p.setdefault('rough_vol_hurst', float(phurst))
                                    if pising:
                                        d_p['ising_regime'] = str(pising)
                        else:
                            for psym, prb, pqt, phurst, pising, prvh in pconn.execute(f"SELECT {sel_ap} FROM qlab_advanced_physics").fetchall():
                                if psym:
                                    d_p = physics_map.setdefault(str(psym), {})
                                    d_p['rbergomi_vol_burst_prob'] = float(prb or 0.0)
                                    d_p['quantum_tunnel_prob'] = float(pqt or 0.0)
                                    if prvh is not None:
                                        d_p['rough_vol_hurst'] = float(prvh)
                                    if phurst is not None:
                                        d_p['rough_hurst_h'] = float(phurst)
                                        d_p.setdefault('rough_vol_hurst', float(phurst))
                                    if pising:
                                        d_p['ising_regime'] = str(pising)
                    if 'qlab_signals' in ptables:
                        qs_cols = {r[1] for r in pconn.execute("PRAGMA table_info(qlab_signals)").fetchall()}
                        if 'hurst_exponent' in qs_cols:
                            qs_ts_col = next((c for c in ('updated_at', 'observed_at', 'as_of') if c in qs_cols), None)
                            if qs_ts_col:
                                for qsym, qh, qts in pconn.execute(f"SELECT symbol, hurst_exponent, {qs_ts_col} FROM qlab_signals").fetchall():
                                    if qsym and qh is not None and _is_fresh_72h(qts):
                                        physics_map.setdefault(str(qsym), {}).setdefault('price_hurst_dfa', float(qh))
                            else:
                                for qsym, qh in pconn.execute("SELECT symbol, hurst_exponent FROM qlab_signals").fetchall():
                                    if qsym and qh is not None:
                                        physics_map.setdefault(str(qsym), {}).setdefault('price_hurst_dfa', float(qh))
                    if 'qlab_lead_lag_arbitrage' in ptables:
                        try:
                            ll_cols = {r[1] for r in pconn.execute("PRAGMA table_info(qlab_lead_lag_arbitrage)").fetchall()}
                            if "signal_type" in ll_cols and "strategy_type" in ll_cols:
                                sel_st = "COALESCE(signal_type, strategy_type)"
                            elif "signal_type" in ll_cols:
                                sel_st = "signal_type"
                            elif "strategy_type" in ll_cols:
                                sel_st = "strategy_type"
                            else:
                                sel_st = "''"
                            sel_er = "expected_return_pct" if "expected_return_pct" in ll_cols else "0.0"
                            sel_cv = "cointegration_verified" if "cointegration_verified" in ll_cols else "NULL"
                            ll_rows = pconn.execute(
                                f"SELECT pair_or_asset, {sel_st}, z_score, {sel_er}, confidence_score, {sel_cv}, timestamp "
                                "FROM qlab_lead_lag_arbitrage ORDER BY id DESC LIMIT 300"
                            ).fetchall()
                            # Pass 1: Ingest directional LEAD_LAG_PROPAGATION (A->B, conf >= 40) with priority
                            for pair_s, st_ll, z_ll, er_ll, conf_ll, _cv_ll, ts_ll in ll_rows:
                                if not pair_s or not _is_fresh_72h(ts_ll):
                                    continue
                                conf_f = float(conf_ll or 0.0)
                                st_u = str(st_ll or '').upper()
                                if st_u != 'SYMPATHY_READTHROUGH' and (st_u == 'LEAD_LAG_PROPAGATION' or (not st_u and '->' in str(pair_s))) and '->' in str(pair_s) and conf_f >= 40.0:
                                    parts_ll = [x.strip().upper() for x in str(pair_s).split('->', 1) if x.strip()]
                                    if len(parts_ll) == 2:
                                        z_f = float(z_ll or 0.0)
                                        er_f = float(er_ll or 0.0)
                                        # Respect signed expected_return_pct or z_score direction
                                        dir_val = er_f if abs(er_f) > 1e-6 else z_f
                                        if abs(dir_val) > 1e-6:
                                            mag = min(1.0, max(abs(z_f) / 4.0, abs(er_f) / 4.0) * min(1.0, conf_f / 75.0))
                                            bias_flw = round(math.copysign(mag, dir_val), 4)
                                            physics_map.setdefault(parts_ll[1], {}).setdefault('lead_lag_bias', bias_flw)
                            # Pass 1b: Ingest DS-2 SYMPATHY_READTHROUGH (Leader->Peer, capped at +-0.45)
                            if bool(self.control.get('downtime_sympathy_graph_enabled', True)) and sel_st != "''":
                                symp_rows = pconn.execute(
                                    f"SELECT pair_or_asset, {sel_st}, z_score, {sel_er}, confidence_score, {sel_cv}, timestamp "
                                    f"FROM qlab_lead_lag_arbitrage WHERE UPPER({sel_st}) = 'SYMPATHY_READTHROUGH' "
                                    "ORDER BY id DESC LIMIT 100"
                                ).fetchall()
                                for pair_s, _st_ll, z_ll, er_ll, conf_ll, _cv_ll, ts_ll in symp_rows:
                                    if not pair_s or not _is_fresh_72h(ts_ll) or '->' not in str(pair_s):
                                        continue
                                    conf_f = float(conf_ll or 0.0)
                                    if conf_f < 40.0:
                                        continue
                                    parts_sy = [x.strip().upper() for x in str(pair_s).split('->', 1) if x.strip()]
                                    if len(parts_sy) == 2:
                                        z_f = float(z_ll or 0.0)
                                        er_f = float(er_ll or 0.0)
                                        dir_val = z_f if abs(z_f) > 1e-6 else er_f
                                        if abs(dir_val) > 1e-6:
                                            mag_sy = min(0.45, max(abs(z_f) / 4.0, abs(er_f) / 4.0) * min(1.0, conf_f / 75.0))
                                            bias_sy = round(math.copysign(mag_sy, dir_val), 4)
                                            d_sy = physics_map.setdefault(parts_sy[1], {})
                                            d_sy.setdefault('lead_lag_bias', bias_sy)
                                            d_sy.setdefault('sympathy_readthrough_bias', bias_sy)
                                            d_sy.setdefault('sympathy_leader', parts_sy[0])
                            # Pass 2: Ingest OU_MEAN_REVERSION (A/B) with CORRECTED sign (residual = log(B) - beta*log(A):
                            # z > 0 => B rich / A cheap => LONG A (+z/6), SHORT B (-z/6))
                            for pair_s, st_ll, z_ll, _er_ll, conf_ll, cv_ll, ts_ll in ll_rows:
                                if not pair_s or not _is_fresh_72h(ts_ll) or '/' not in str(pair_s):
                                    continue
                                st_u = str(st_ll or '').upper()
                                if st_u and st_u != 'OU_MEAN_REVERSION':
                                    continue
                                conf_f = float(conf_ll or 0.0)
                                coint_ok = bool(int(cv_ll)) if cv_ll is not None else (conf_f >= 75.0)
                                if not (coint_ok and conf_f >= 60.0) and conf_f < 82.0:
                                    continue
                                parts = [x.strip().upper() for x in str(pair_s).split('/') if x.strip()]
                                z_f = float(z_ll or 0.0)
                                if len(parts) == 2 and abs(z_f) >= 1.5:
                                    bias_a = max(-1.0, min(1.0, z_f / 6.0))
                                    bias_b = max(-1.0, min(1.0, -z_f / 6.0))
                                    physics_map.setdefault(parts[0], {}).setdefault('lead_lag_bias', round(bias_a, 4))
                                    physics_map.setdefault(parts[1], {}).setdefault('lead_lag_bias', round(bias_b, 4))
                        except Exception:
                            pass
                    if 'osint_radar_signals' in ptables:
                        try:
                            osint_target_syms = sorted({str(s).strip().upper() for s in (active_scan_set | set(selected)) if str(s).strip()})
                            if osint_target_syms:
                                ph_os = ','.join('?' for _ in osint_target_syms)
                                osint_rows = pconn.execute(
                                    "SELECT symbol, composite_bias, confidence, risk_veto, COALESCE(timestamp, updated_at, '') "
                                    f"FROM osint_radar_signals WHERE UPPER(symbol) IN ({ph_os}) ORDER BY id DESC",
                                    tuple(osint_target_syms),
                                ).fetchall()
                            else:
                                osint_rows = pconn.execute(
                                    "SELECT symbol, composite_bias, confidence, risk_veto, COALESCE(timestamp, updated_at, '') "
                                    "FROM osint_radar_signals ORDER BY id DESC LIMIT 500"
                                ).fetchall()
                            for osym, obias, oconf, oveto, ots in osint_rows:
                                if not osym or not _is_fresh_72h(ots):
                                    continue
                                su_o = str(osym).strip().upper()
                                d_o = physics_map.setdefault(su_o, {})
                                if 'osint_bias' not in d_o:
                                    d_o['osint_bias'] = round(float(obias or 0.0), 4)
                                    d_o['osint_confidence'] = round(float(oconf or 0.5), 4)
                                    d_o['osint_risk_veto'] = bool(int(oveto or 0))
                        except Exception:
                            pass
        except Exception:
            pass

        opt_cal = (self.ledger.get('option_sim_calibration') or {}) if hasattr(self.ledger, 'get') else {}
        try:
            from .option_sim_tracker import predict_calibrated_option_ev
            if not opt_cal:
                import sqlite3
                from contextlib import closing
                mem_db_cal = self.root / 'database/trading_memory.db'
                if mem_db_cal.exists():
                    with closing(sqlite3.connect(f'file:{mem_db_cal.as_posix()}?mode=ro', uri=True, timeout=10.0)) as c_cal:
                        c_cal.execute('PRAGMA busy_timeout=10000;')
                        t_cal = {r[0] for r in c_cal.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                        if 'option_sim_calibration' in t_cal:
                            r_cal = c_cal.execute("SELECT payload FROM option_sim_calibration WHERE id = 1").fetchone()
                            if r_cal and r_cal[0]:
                                opt_cal = json.loads(r_cal[0])
        except Exception:
            predict_calibrated_option_ev = None

        ci_signals_map = {}
        try:
            from .ci_foundation_engine import load_ci_signals_map
            ci_signals_map = load_ci_signals_map(self.root / 'database/trading_memory.db', max_age_intraday_s=1200.0)
        except Exception:
            pass

        risk_marks_state = (self.ledger.get('risk_marks') or {}) if hasattr(self.ledger, 'get') else {}
        halt_state = self.ledger.get('halt') if hasattr(self.ledger, 'get') else None
        live_day_pnl = float(risk_marks_state.get('day_pnl') or 0.0) if isinstance(risk_marks_state, dict) else 0.0
        daily_loss_frac = float(self.control.get('daily_loss_fraction', 0.05))
        loss_anchor = (float(risk_marks_state.get('day_start') or 0.0) if isinstance(risk_marks_state, dict) else 0.0) or eq
        dyn_daily_loss_limit = -(loss_anchor * daily_loss_frac) if loss_anchor > 0.0 else -150.0
        ledger_halted = bool(halt_state) or (loss_anchor > 0.0 and live_day_pnl <= dyn_daily_loss_limit)
        rth_gpu_max_age = float(self.control.get('option_gpu_max_age_seconds', 180.0) or 180.0)

        def _apply_earnings_iv_crush_veto(cand_obj, sym_name, dte_val, nlp_val):
            e_risk = earnings_risk_map.get(sym_name) if isinstance(earnings_risk_map, dict) else None
            ivc_info = earnings_iv_crush_map.get(str(sym_name or '').upper()) if isinstance(earnings_iv_crush_map, dict) else None
            return evaluate_earnings_iv_crush_veto(
                cand_obj,
                earnings_risk=e_risk,
                iv_crush_info=ivc_info,
                dte_val=float(dte_val),
                nlp_val=float(nlp_val),
                min_severe_sample_events=int(
                    self.control.get(
                        'earnings_severe_veto_min_events',
                        self.control.get('earnings_iv_crush_min_severe_events', 3),
                    )
                    or 3
                ),
                cfg=self.control,
            )

        def _attach_ci_repricing(cand_obj, sym_name, ci_sig, spot_px, entry_px, dte_val, iv_val, q_div_val):
            from .ci_foundation_engine import (
                resolve_ci_directional_weight,
                resolve_ci_rank_weight,
                scale_ci_signal_to_horizon,
            )
            from .option_sim_tracker import reprice_option_ci_quantiles
            ci_sig_1h = scale_ci_signal_to_horizon(ci_sig, target_trading_hrs=1.0)
            ci_rep = reprice_option_ci_quantiles(
                ci_sig_1h,
                spot=float(spot_px),
                strike=float(cand_obj.get('strike') or 0.0),
                dte_days=float(dte_val),
                iv=float(iv_val),
                option_type=str(cand_obj.get('type') or cand_obj.get('option_type') or 'call'),
                horizon_trading_hrs=1.0,
                risk_free_rate=0.045,
                dividend_yield=float(q_div_val),
                spot_vol_rho=float(cand_obj['symbol_rho']) if cand_obj.get('symbol_rho') is not None else None,
            )
            ci_fair_val = float(ci_rep.get('opt_mean_60m') or 0.0)
            ci_w_val = float(ci_sig.get('effective_weight') or 0.0)
            ci_dir_w_val = resolve_ci_directional_weight(ci_sig)
            ci_rk_w_val = resolve_ci_rank_weight(ci_sig)
            cand_obj['ci_effective_weight'] = round(ci_w_val, 4)
            cand_obj['ci_directional_weight'] = round(ci_dir_w_val, 4)
            cand_obj['ci_rank_weight'] = round(ci_rk_w_val, 4)
            cand_obj['ci_rank_score'] = round(float(ci_sig.get('ci_rank_score') or 0.0), 4)
            cand_obj['ci_cal_prob'] = round(float(ci_sig.get('calibrated_continuation_prob') or ci_sig.get('continuation_prob') or 0.50), 4)
            if ci_sig.get('brier_skill') is not None:
                cand_obj['ci_brier_skill'] = round(float(ci_sig.get('brier_skill') or 0.0), 5)
            cand_obj['ci_ref_spot'] = round(float(spot_px), 4)
            cand_obj['ci_signal_horizon'] = str(ci_sig.get('horizon_key') or 'intraday_1h')
            if ci_sig.get('ci_multi_horizon_coherence') is not None:
                cand_obj['ci_multi_horizon_coherence'] = round(float(ci_sig['ci_multi_horizon_coherence']), 4)
            if ci_sig.get('ci_vol_q50_median') is not None:
                cand_obj['ci_vol_q50_median'] = round(float(ci_sig['ci_vol_q50_median']), 4)
            if ci_sig.get('ci_short_dip_prob') is not None:
                cand_obj['ci_short_dip_prob'] = round(float(ci_sig['ci_short_dip_prob']), 4)
            if ci_sig.get('ci_q30_short') is not None:
                cand_obj['ci_q30_short'] = round(float(ci_sig['ci_q30_short']), 5)
            if ci_dir_w_val > 0.0 and ci_fair_val > 0.0:
                cand_obj['ci_option_fair_value'] = round(ci_fair_val, 4)
                cand_obj['ci_option_ev_usd'] = round((ci_fair_val - float(entry_px)) * 100.0, 2)
            else:
                cand_obj.pop('ci_option_fair_value', None)
                cand_obj.pop('ci_option_ev_usd', None)
            cand_obj['ci_opt_q10_60m'] = ci_rep.get('opt_q10_60m')
            cand_obj['ci_opt_q50_60m'] = ci_rep.get('opt_q50_60m')
            cand_obj['ci_opt_q90_60m'] = ci_rep.get('opt_q90_60m')
            # CMAR analog payoff replay uses unmutated ci_sig so analog returns align with ci_sig['horizon_key']
            cmar_res = compute_cmar_option_replay(
                ci_sig,
                spot=float(spot_px),
                strike=float(cand_obj.get('strike') or 0.0),
                dte_days=float(dte_val),
                iv=float(iv_val),
                option_type=str(cand_obj.get('type') or cand_obj.get('option_type') or 'call'),
                entry_px=float(entry_px),
                dividend_yield=float(q_div_val),
                risk_free_rate=0.045,
            )
            cand_obj.update(cmar_res)
            return ci_dir_w_val, ci_rk_w_val

        def _eval_eligibility(cand_dict, sym_name):
            cand_dict.pop('calibrated_ev_usd', None)
            cand_dict.pop('calibrated_expected_ev_usd', None)
            cand_dict.pop('calibrated_position_ev_usd', None)
            sym_phys = physics_map.get(sym_name) or {}
            sym_fp_d = sym_phys.get('fokker_planck_pinn_drift') if isinstance(sym_phys, dict) else None
            sym_mf_vec = (mom_feats_w.get(sym_name) or {}).get('features') or []
            sym_r5_v = sym_mf_vec[0] if len(sym_mf_vec) >= 1 else None
            return eval_option_eligibility(
                cand_dict=cand_dict,
                sym_name=sym_name,
                cat_net=float(cat_net_map.get(sym_name, 0.0)),
                opt_cal=opt_cal,
                predict_calibrated_option_ev=predict_calibrated_option_ev,
                max_candidate_budget=max_candidate_budget,
                std_candidate_budget=std_candidate_budget,
                research_bp=research_bp,
                hard_liq_cap=hard_liq_cap,
                real_liq=real_liq,
                eff_padding=eff_padding,
                today_date=today,
                sniper_mode=sniper_active,
                sniper_cfg=self.control,
                macro_regime=macro_reg_w,
                fp_drift=sym_fp_d,
                r5=sym_r5_v,
            )

        prev_gpu_map = {}
        _GPU_PRESERVE_KEYS = (
            'gpu_mc_price', 'gpu_rn_mc_price', 'gpu_lsm_price', 'gpu_early_exercise_premium',
            'gpu_mc_pop', 'gpu_phys_pop', 'gpu_rn_pop', 'gpu_first_passage_tp_pop', 'gpu_stop_out_prob',
            'gpu_optimal_tp_pct', 'gpu_pathwise_ev', 'gpu_total_trade_ev', 'gpu_mc_ev',
            'gpu_snell_ev', 'gpu_snell_opt_stop_prob', 'gpu_snell_surface',
            'cos_fair_price', 'cos_smile_edge_usd', 'symbol_rho',
            'gpu_mc_cvar99', 'gpu_stopped_cvar99', 'gpu_device', 'gpu_priced_at',
            'gpu_ref_spot', 'gpu_ref_bid', 'gpu_ref_ask', 'gpu_ref_maker_px', 'gpu_ref_iv',
            'vanna', 'charm', 'vomma',
            'iv_surface_residual', 'fitted_iv', 'skew_slope', 'smile_convexity',
            'bl_pq_edge_ratio', 'bl_w1_divergence', 'bl_q_up_prob', 'ci_vega_edge',
            'cmar_option_win_rate', 'cmar_option_mfe_p75', 'cmar_option_mae_p25',
            'atm_delta_sweet_spot', 'atm_delta_bonus',
            'l2_obi', 'underlying_obi5', 'microprice',
            'risk_guard_kelly_corridor', 'risk_guard_kelly_f', 'risk_guard_kelly_usd',
            'sim_mu_eff', 'sim_iv_eff',
            'sim_mc_fair_ev', 'sim_path_z_score', 'sim_directional_z',
            'contract_realized_vol', 'contract_empirical_pop', 'contract_mfe_mae_ratio',
            'calibrated_ev_usd', 'calibrated_expected_ev_usd', 'calibrated_position_ev_usd',
            'calibrated_expected_return', 'underlying_r1', 'sniper_qualified',
            'dividend_yield', 'ex_dividend_date', 'dividend_per_share',
            'ci_rank_score', 'ci_rank_weight', 'ci_directional_weight', 'ci_cal_prob',
            'ci_multi_horizon_coherence', 'ci_vol_q50_median', 'ci_short_dip_prob', 'ci_q30_short',
            'rough_hurst_h', 'rough_vol_hurst', 'price_hurst_dfa', 'ising_regime', 'lead_lag_bias',
            'osint_bias', 'osint_confidence', 'osint_risk_veto',
            'dossier_conviction', 'dossier_risk_veto',
            'osint_mu_contrib', 'dossier_mu_contrib', 'regime_mu_contrib',
        )

        def _extract_prev_gpu(pr_obj, row_updated_at=None):
            d_prev = {k: pr_obj[k] for k in _GPU_PRESERVE_KEYS if k in pr_obj and pr_obj[k] is not None}
            if not d_prev.get('gpu_priced_at') and any(
                d_prev.get(gk) is not None for gk in ('gpu_mc_price', 'gpu_mc_pop', 'gpu_pathwise_ev', 'gpu_ref_spot')
            ):
                prior_gpu_ts = pr_obj.get('observed_at') or pr_obj.get('quote_at') or row_updated_at
                if prior_gpu_ts:
                    d_prev['gpu_priced_at'] = prior_gpu_ts
            if 'gpu_ref_spot' not in d_prev and pr_obj.get('spot') is not None:
                d_prev['gpu_ref_spot'] = pr_obj['spot']
            if 'gpu_ref_bid' not in d_prev and pr_obj.get('bid') is not None:
                d_prev['gpu_ref_bid'] = pr_obj['bid']
            if 'gpu_ref_ask' not in d_prev and pr_obj.get('ask') is not None:
                d_prev['gpu_ref_ask'] = pr_obj['ask']
            if 'gpu_ref_maker_px' not in d_prev and pr_obj.get('maker_entry_price') is not None:
                d_prev['gpu_ref_maker_px'] = pr_obj['maker_entry_price']
            if 'gpu_ref_iv' not in d_prev:
                iv_p = (pr_obj.get('greeks') or {}).get('iv') or pr_obj.get('iv')
                if iv_p is not None:
                    d_prev['gpu_ref_iv'] = iv_p
            return d_prev

        try:
            prev_hours = 24 if is_session_open else 96
            cutoff_prev = (datetime.now(timezone.utc) - timedelta(hours=prev_hours)).isoformat()
            with self.store.connect() as c:
                for p_raw, p_upd in c.execute(
                    "SELECT payload, updated_at FROM option_research WHERE updated_at>=? AND payload IS NOT NULL AND payload != '' "
                    "AND json_extract(payload, '$.gpu_mc_pop') IS NOT NULL ORDER BY updated_at DESC LIMIT 3500",
                    (cutoff_prev,)
                ).fetchall():
                    if not p_raw:
                        continue
                    try:
                        pr = json.loads(p_raw)
                        pcid = pr.get('contract_id')
                        if pcid and pcid not in prev_gpu_map and pr.get('gpu_mc_pop') is not None:
                            prev_gpu_map[pcid] = _extract_prev_gpu(pr, row_updated_at=p_upd)
                    except Exception:
                        pass
                if held_opt_cids:
                    ph_cids = ','.join('?' for _ in held_opt_cids)
                    for p_raw, p_upd in c.execute(
                        f"SELECT payload, updated_at FROM option_research WHERE contract_id IN ({ph_cids}) AND payload IS NOT NULL AND payload != ''",
                        tuple(held_opt_cids),
                    ).fetchall():
                        try:
                            pr = json.loads(p_raw)
                            pcid = pr.get('contract_id')
                            if pcid and pcid not in prev_gpu_map and pr.get('gpu_mc_pop') is not None:
                                prev_gpu_map[pcid] = _extract_prev_gpu(pr, row_updated_at=p_upd)
                        except Exception:
                            pass
        except Exception:
            pass

        # Live Robinhood Level 2 Order Book Depth (get_equity_price_book, max 4 symbols/call)
        l2_book_map = {}
        if 'get_equity_price_book' in getattr(self.broker, 'schemas', {}):
            from .service import compute_order_book_microstructure
            for pb_idx in range(0, len(selected), 4):
                pb_chunk = selected[pb_idx:pb_idx + 4]
                if not pb_chunk:
                    continue
                try:
                    pb_res = self.broker.call('get_equity_price_book', {'symbols': pb_chunk})
                    pb_items = (pb_res.get('results') or pb_res.get('books') or pb_res.get('price_books') or []) if isinstance(pb_res, dict) else []
                    for pb_row in pb_items:
                        if isinstance(pb_row, dict):
                            pb_sym = str(pb_row.get('symbol') or (pb_row.get('price_book') or {}).get('symbol') or '').upper()
                            if pb_sym:
                                l2_book_map[pb_sym] = compute_order_book_microstructure(pb_row)
                except Exception:
                    pass

        phase_timings_ms['setup_ms'] = round((time.perf_counter() - t_cycle_start) * 1000.0, 2)
        t_quotes_start = time.perf_counter()

        # Batch equity quotes in chunks of 20 (avoiding 24 single-symbol broker round-trips)
        batched_eq_quotes = {}
        for eq_off in range(0, len(selected), 20):
            eq_chunk = selected[eq_off:eq_off + 20]
            if not eq_chunk:
                continue
            try:
                eq_res = self.broker.call('get_equity_quotes', {'symbols': eq_chunk}) or {}
                for eq_row in (eq_res.get('results') or []):
                    if not isinstance(eq_row, dict):
                        continue
                    q_inner = eq_row.get('quote') if isinstance(eq_row.get('quote'), dict) else eq_row
                    if not isinstance(q_inner, dict):
                        continue
                    q_sym = str(q_inner.get('symbol') or eq_row.get('symbol') or '').strip().upper()
                    if not q_sym and len(eq_chunk) == 1:
                        q_sym = str(eq_chunk[0]).strip().upper()
                    if q_sym:
                        batched_eq_quotes[q_sym] = q_inner
            except Exception:
                # Fall back to single-symbol call inside the loop so a single bad symbol is pruned cleanly
                pass
        t_eq_batch_mono = time.perf_counter()

        chain_cache_ttl = float(self.cfg.get('option_chain_cache_ttl_seconds', 2700.0) or 2700.0)
        today_iso = today.isoformat()
        pending_quote_writes = []
        # Evict prior-day entries from intraday chain & instrument caches
        self._chain_cache = {k: v for k, v in self._chain_cache.items() if isinstance(k, tuple) and len(k) >= 2 and k[1] == today_iso}
        self._instruments_cache = {k: v for k, v in self._instruments_cache.items() if isinstance(k, tuple) and len(k) >= 3 and k[2] == today_iso}

        for symbol in selected:
            try:
                from .service import normalize_equity_quote
                raw_eq = batched_eq_quotes.get(str(symbol).upper())
                if raw_eq is None:
                    quotes = self.broker.call('get_equity_quotes', {'symbols': [symbol]}).get('results', []) or []
                    raw_eq = quotes[0]['quote']
                underlying=normalize_equity_quote(raw_eq);spot=(underlying['bid']+underlying['ask'])/2
                if not is_session_open or (underlying['ask'] - underlying['bid']) / max(spot, 0.01) > 0.008:
                    reg_close = finite(raw_eq.get('last_trade_price')) or finite(raw_eq.get('previous_close'))
                    if reg_close and reg_close > 0:
                        spot = reg_close
                now_q_utc = datetime.now(timezone.utc)
                underlying_chk = underlying
                if underlying.get('received_at') and abs((parse_timestamp(str(underlying['received_at'])) - now_q_utc).total_seconds()) > 60.0:
                    underlying_chk = {**underlying, 'received_at': now_q_utc.isoformat()}
                err = validate_quote(underlying_chk, quote_max_age, now=now_q_utc, allow_offhours=True, enforce_spread_guard=False)
                if err and (is_session_open or spot <= 0): raise ValueError(f'Underlying quote invalid: {err}')
                if spot < 5.0:
                    continue
                is_held_sym_opt = symbol in held_opt_syms_set
                held_cids_for_sym = {
                    str(hc) for hc, hp in (held_opt_raw.items() if isinstance(held_opt_raw, dict) else [])
                    if isinstance(hp, dict) and str(hp.get('symbol') or '') == symbol and float(hp.get('quantity') or 0.0) > 0
                }
                chain_ck = (symbol, today_iso)
                now_mono_ch = time.monotonic()
                cached_ch = self._chain_cache.get(chain_ck)
                if cached_ch is not None and (now_mono_ch - cached_ch[0]) <= chain_cache_ttl:
                    chains = cached_ch[1]
                else:
                    chains = self.broker.call('get_option_chains', {'underlying_symbol': symbol}).get('chains', []) or []
                    if chains:
                        self._chain_cache[chain_ck] = (now_mono_ch, chains)
                contracts=[]
                sym_upper_w = str(symbol or '').upper()
                chain_min_ticks = (
                    {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00}
                    if sym_upper_w in ALL_PRICE_PENNY_SYMBOLS
                    else (
                        {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
                        if symbol in self.control.get('options_core_universe', [])
                        else {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
                    )
                )
                is_penny = (sym_upper_w in ALL_PRICE_PENNY_SYMBOLS) or (symbol in self.control.get('options_core_universe', []))
                for chain in chains:
                    if not chain.get('can_open_position'):continue
                    c_ticks = chain.get('min_ticks')
                    # Always honor Robinhood's authoritative chain['min_ticks'] FIRST; restrict all-price $0.01 fallback strictly to SPY/QQQ/IWM
                    if isinstance(c_ticks, dict) and c_ticks and (c_ticks.get("below_tick") is not None or c_ticks.get("above_tick") is not None):
                        bt_v = float(c_ticks.get("below_tick") or 0.01)
                        at_v = float(c_ticks.get("above_tick") or (0.01 if sym_upper_w in ALL_PRICE_PENNY_SYMBOLS else 0.05))
                        co_v = float(c_ticks.get("cutoff_price") or 3.00)
                        chain_min_ticks = {
                            "below_tick": bt_v if bt_v > 0 else 0.01,
                            "above_tick": at_v if at_v > 0 else 0.05,
                            "cutoff_price": co_v if co_v > 0 else 3.00,
                        }
                        is_penny = chain_min_ticks["below_tick"] <= 0.01 + 1e-9
                    elif sym_upper_w in ALL_PRICE_PENNY_SYMBOLS:
                        chain_min_ticks = {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00}
                        is_penny = True
                    held_exp_for_sym = [
                        str(hp.get('expiration_date') or '')[:10]
                        for hp in (held_opt_raw.values() if isinstance(held_opt_raw, dict) else [])
                        if isinstance(hp, dict) and str(hp.get('symbol') or '') == symbol and float(hp.get('quantity') or 0.0) > 0 and hp.get('expiration_date')
                    ]
                    chain_exp_list = list(chain.get('expiration_dates', []) or [])
                    chain_exp_set = set(chain_exp_list)
                    from .calendar import get_effective_min_dte as _chain_eff_min_dte
                    eff_chain_min_dte = _chain_eff_min_dte(
                        int(self.cfg['option_min_dte']),
                        config=self.control,
                        ref_date=today,
                    )
                    expiries=[d for d in chain_exp_list if eff_chain_min_dte<=(datetime.fromisoformat(str(d).strip()[:10]).date()-today).days<=self.cfg['option_max_dte'] or d in held_exp_for_sym]
                    if not expiries:continue
                    # Prioritize 3rd-Friday Monthly OpEx (10x-50x OI, tightest spreads, lower daily theta) inside the active DTE corridor.
                    monthly_opex = next(
                        (
                            d for d in expiries
                            if eff_chain_min_dte <= (datetime.fromisoformat(str(d).strip()[:10]).date() - today).days <= self.cfg['option_max_dte']
                            and _is_monthly_opex_date(d, chain_exp_set)
                        ),
                        None,
                    )
                    sweet_8_21_pool = [d for d in expiries if max(8, eff_chain_min_dte) <= (datetime.fromisoformat(str(d).strip()[:10]).date() - today).days <= 21]
                    sweet_8_21 = (
                        next((d for d in sweet_8_21_pool if _is_monthly_opex_date(d, chain_exp_set)), None)
                        or next((d for d in sweet_8_21_pool if 12 <= (datetime.fromisoformat(str(d).strip()[:10]).date() - today).days <= 21), None)
                        or (sweet_8_21_pool[0] if sweet_8_21_pool else None)
                    )
                    mid_21_35_pool = [d for d in expiries if 21 < (datetime.fromisoformat(str(d).strip()[:10]).date() - today).days <= 35]
                    mid_21_35 = (
                        next((d for d in mid_21_35_pool if _is_monthly_opex_date(d, chain_exp_set)), None)
                        or (mid_21_35_pool[0] if mid_21_35_pool else None)
                    )
                    short_cat = next((d for d in expiries if max(2, eff_chain_min_dte) <= (datetime.fromisoformat(str(d).strip()[:10]).date()-today).days <= 7), None)
                    if not (monthly_opex or sweet_8_21 or mid_21_35):
                        short_cat = short_cat or expiries[0]
                    non_held_dates = [
                        d for d in dict.fromkeys([monthly_opex, mid_21_35, sweet_8_21, short_cat, expiries[len(expiries)//2]])
                        if d and d in chain_exp_set and d not in held_exp_for_sym
                    ][:3]
                    dates = [d for d in dict.fromkeys(held_exp_for_sym + non_held_dates) if d and d in chain_exp_set]
                    if not dates:
                        dates=[d for d in dict.fromkeys([monthly_opex, mid_21_35, sweet_8_21, short_cat, expiries[len(expiries)//2]]) if d][:3]
                    dates_joined = ','.join(dates)
                    inst_ck = (str(chain['id']), dates_joined, today_iso)
                    cached_inst = self._instruments_cache.get(inst_ck)
                    cached_inst_valid = False
                    if cached_inst is not None and (now_mono_ch - cached_inst[0]) <= chain_cache_ttl:
                        if not held_cids_for_sym:
                            cached_inst_valid = True
                        else:
                            cached_ids_set = {str(ix.get('id') or '') for ix in cached_inst[1]}
                            cached_inst_valid = held_cids_for_sym.issubset(cached_ids_set)
                    if cached_inst_valid:
                        instruments = [dict(ix) for ix in cached_inst[1]]
                    else:
                        instruments=self.broker.pages('get_option_instruments',{'chain_id':chain['id'],'expiration_dates':dates_joined,
                            'state':'active','tradability':'tradable'},'instruments')
                        if instruments:
                            self._instruments_cache[inst_ck] = (now_mono_ch, [dict(ix) for ix in instruments])
                    eligible=[i for i in instruments if .65*spot<=float(i['strike_price'])<=1.5*spot or i.get('id') in held_opt_cids]
                    for i in eligible:
                        i['min_ticks'] = chain_min_ticks
                        i['penny_pilot'] = is_penny
                    # Balance puts/calls and expiries, and include 0.30-0.44 |delta| OTM strikes on megacaps/ETFs in Sniper mode.
                    groups={}
                    for i in eligible:groups.setdefault((i['expiration_date'],i['type']),[]).append(i)
                    per_grp = max(1, self.cfg['option_contracts_per_underlying'] // max(1, len(groups)))
                    for (_, grp_type), values in groups.items():
                        values.sort(key=lambda i:(0 if i.get('id') in held_opt_cids else 1, abs(float(i['strike_price'])/spot-1)))
                        if sniper_active and per_grp >= 4:
                            atm_n = max(2, per_grp // 2)
                            otm_n = max(2, per_grp - atm_n)
                            picked_grp = list(values[:atm_n])
                            picked_ids = {x['id'] for x in picked_grp}
                            if grp_type == 'call':
                                otm_pool = [x for x in values if x['id'] not in picked_ids and 1.015 * spot <= float(x['strike_price']) <= 1.12 * spot]
                                otm_pool.sort(key=lambda i: abs(float(i['strike_price']) / spot - 1.045))
                            else:
                                otm_pool = [x for x in values if x['id'] not in picked_ids and 0.88 * spot <= float(x['strike_price']) <= 0.985 * spot]
                                otm_pool.sort(key=lambda i: abs(float(i['strike_price']) / spot - 0.955))
                            for x in otm_pool[:otm_n]:
                                picked_grp.append(x)
                                picked_ids.add(x['id'])
                            if len(picked_grp) < per_grp:
                                for x in values:
                                    if x['id'] not in picked_ids:
                                        picked_grp.append(x)
                                        picked_ids.add(x['id'])
                                        if len(picked_grp) >= per_grp:
                                            break
                            contracts.extend(picked_grp)
                        else:
                            contracts.extend(values[:per_grp])
                history=self.store.history(symbol)
                prices=[r['close'] for r in history]
                prev_close_u = finite(raw_eq.get('adjusted_previous_close')) or finite(raw_eq.get('previous_close'))
                if (not prev_close_u or prev_close_u <= 0) and history:
                    last_bar_dt = str(history[-1].get('as_of') or '')[:10]
                    if last_bar_dt == today.isoformat() and len(prices) >= 2:
                        prev_close_u = float(prices[-2])
                    elif prices:
                        prev_close_u = float(prices[-1])
                underlying_r1 = round((spot - prev_close_u) / prev_close_u, 5) if (prev_close_u and prev_close_u > 0) else None
                scan=universe.get(symbol,{}).get('payload',{}).get('scanner',{})
                rank=finite(scan.get('IV rank'))
                for offset in range(0,len(contracts),20):
                    batch=contracts[offset:offset+20];by_id={i['id']:i for i in batch}
                    data=self.broker.call('get_option_quotes',{'instrument_ids':list(by_id)})
                    for row in data.get('results',[]) or []:
                        q=(row or {}).get('quote')
                        if not q or q.get('instrument_id') not in by_id:continue
                        instrument=by_id[q['instrument_id']]
                        now_oq_utc = datetime.now(timezone.utc)
                        normalized={'symbol':symbol,'bid':q['bid_price'],'ask':q['ask_price'],'observed_at':q['updated_at'],
                                     'received_at':now_oq_utc.isoformat(),'source':'robinhood','synthetic':False}
                        reason=validate_quote(normalized, quote_max_age, now=now_oq_utc, allow_offhours=True, enforce_spread_guard=False)
                        if reason:rejected[reason]=rejected.get(reason,0)+1;continue
                        days=max(0,(datetime.fromisoformat(str(instrument.get('expiration_date') or instrument.get('expiration') or '').strip()[:10]).date()-today).days)
                        replay_days=max(1,round(days*252/365))
                        p_win=prices[-120:] if len(prices)>120 else prices
                        gap_exhaust = 0.0
                        gap_base_px = prev_close_u if (prev_close_u and prev_close_u > 0) else (p_win[-1] if (p_win and p_win[-1] > 0) else 0.0)
                        if gap_base_px > 0:
                            gap_ret = (spot - gap_base_px) / gap_base_px
                            if instrument['type'] == 'call' and gap_ret > 0.015:
                                gap_exhaust = min(0.06, (gap_ret - 0.015) * 0.45)
                            elif instrument['type'] == 'put' and gap_ret < -0.015:
                                gap_exhaust = min(0.06, (-gap_ret - 0.015) * 0.45)
                        q_ask_f = finite(q.get('ask_price')) or 0.0
                        q_delta_f = abs(finite(q.get('delta')) or 0.35)
                        stop_stock_move = (0.30 * q_ask_f / max(0.15, q_delta_f * max(spot, 1.0))) if q_ask_f > 0 else 0.08
                        replay = []
                        for j in range(max(0, len(p_win) - replay_days)):
                            base_p = p_win[j]
                            if base_p <= 0:
                                continue
                            path_rets = [p_win[k] / base_p - 1.0 for k in range(j + 1, j + replay_days + 1)]
                            if not path_rets:
                                continue
                            term_ret = path_rets[-1]
                            if instrument['type'] == 'call':
                                best_idx = max(range(len(path_rets)), key=lambda idx: path_rets[idx])
                                worst_before_best = min(path_rets[:best_idx + 1])
                                if worst_before_best <= -stop_stock_move:
                                    eff_ret = worst_before_best
                                else:
                                    eff_ret = 0.55 * path_rets[best_idx] + 0.45 * term_ret - gap_exhaust
                            else:
                                best_idx = min(range(len(path_rets)), key=lambda idx: path_rets[idx])
                                worst_before_best = max(path_rets[:best_idx + 1])
                                if worst_before_best >= stop_stock_move:
                                    eff_ret = worst_before_best
                                else:
                                    eff_ret = 0.55 * path_rets[best_idx] + 0.45 * term_ret + gap_exhaust
                            replay.append(eff_ret)
                        result=evaluate_contract(instrument,q,spot,replay,rank,dte_days=days);evaluated+=1
                        is_held_inst = instrument['id'] in held_opt_cids
                        live_intr_r = max(0.0, spot - float(result['strike'])) if result['type'] == 'call' else max(0.0, float(result['strike']) - spot)
                        c_bid_px_r = float(result.get('bid') or 0.0)
                        c_ask_px_r = float(result.get('ask') or 0.0)
                        prev_gpu_fresh_ok = False
                        pg_gpu_stale = False
                        if instrument['id'] in prev_gpu_map:
                            pg_item = prev_gpu_map[instrument['id']]
                            pg_ref_sp = finite(pg_item.get('gpu_ref_spot'))
                            pg_ref_ask = finite(pg_item.get('gpu_ref_ask'))
                            pg_mc_px = finite(pg_item.get('gpu_mc_price'))
                            pg_spot_drifted = bool(pg_ref_sp and pg_ref_sp > 0.0 and abs(spot - pg_ref_sp) / pg_ref_sp > 0.015)
                            pg_ask_drifted = bool(pg_ref_ask and pg_ref_ask > 0.0 and c_ask_px_r > 0.0 and abs(c_ask_px_r - pg_ref_ask) / pg_ref_ask > 0.04)
                            pg_sub_intrinsic = bool(pg_mc_px is not None and pg_mc_px < live_intr_r - 1e-4)
                            pg_gpu_stale = False
                            if is_session_open and not is_held_inst:
                                pg_ts_s = pg_item.get('gpu_priced_at')
                                if pg_ts_s:
                                    try:
                                        pg_age_s = (now_oq_utc - parse_timestamp(str(pg_ts_s))).total_seconds()
                                        if pg_age_s > max(300.0, 2.0 * rth_gpu_max_age):
                                            pg_gpu_stale = True
                                    except Exception:
                                        pass
                            # Never carry forward spot-drifted, ask-drifted, or sub-intrinsic GPU prices onto non-held contracts
                            # (preserve prior gpu_priced_at timestamp for P0-2 auditability; block execution_eligible when RTH-stale!)
                            prev_gpu_fresh_ok = bool(
                                is_held_inst or (not pg_spot_drifted and not pg_ask_drifted and not pg_sub_intrinsic)
                            )
                            if prev_gpu_fresh_ok:
                                for pk, pv in pg_item.items():
                                    if pv is not None:
                                        result[pk] = pv
                                # On held-contract fallback when spot drifted or prior price dropped below live intrinsic,
                                # Delta-Gamma re-anchor gpu_mc_price to live spot before clamping >= intrinsic AND sync gpu_ref_spot
                                # so downstream option_sim_tracker never double-counts (spot - gpu_ref_spot).
                                if is_held_inst and (pg_spot_drifted or pg_sub_intrinsic) and result.get('gpu_mc_price') is not None:
                                    pg_mc_cur = float(result['gpu_mc_price'])
                                    if pg_ref_sp and pg_ref_sp > 0.0:
                                        pg_g = result.get('greeks') or {}
                                        pg_d = finite(pg_g.get('delta'))
                                        if pg_d is None:
                                            pg_d = 0.50 if result['type'] == 'call' else -0.50
                                        elif result['type'] == 'put' and pg_d > 0.0:
                                            pg_d = -pg_d
                                        elif result['type'] == 'call' and pg_d < 0.0:
                                            pg_d = -pg_d
                                        pg_gam = max(0.0, finite(pg_g.get('gamma')) or 0.0)
                                        pg_ds = spot - float(pg_ref_sp)
                                        pg_mc_cur = pg_mc_cur + pg_d * pg_ds + 0.5 * pg_gam * (pg_ds ** 2)
                                    result['gpu_mc_price'] = round(max(0.01, live_intr_r, pg_mc_cur), 4)
                                    result['gpu_ref_spot'] = round(float(spot), 4)
                                elif result.get('gpu_mc_price') is not None and float(result['gpu_mc_price']) < live_intr_r:
                                    result['gpu_mc_price'] = round(max(float(result['gpu_mc_price']), live_intr_r), 4)
                                    result['gpu_ref_spot'] = round(float(spot), 4)
                                if result.get('gpu_lsm_price') is not None and float(result['gpu_lsm_price']) < live_intr_r:
                                    result['gpu_lsm_price'] = round(max(float(result['gpu_lsm_price']), live_intr_r), 4)
                        sym_div_meta = div_meta_map.get(symbol) or {}
                        q_div_sym = float(div_yield_map.get(symbol, 0.0) or 0.0)
                        result['dividend_yield'] = round(q_div_sym, 6)
                        if sym_div_meta.get('ex_dividend_date'):
                            result['ex_dividend_date'] = sym_div_meta['ex_dividend_date']
                        if float(sym_div_meta.get('dividend_per_share') or 0.0) > 0.0:
                            result['dividend_per_share'] = round(float(sym_div_meta['dividend_per_share']), 6)
                        result['min_ticks'] = instrument.get('min_ticks') or chain_min_ticks
                        result['penny_pilot'] = bool(instrument.get('penny_pilot', is_penny))
                        result['dte_days'] = days
                        maker_px_r = compute_stage1_maker_price(c_bid_px_r, c_ask_px_r, result['min_ticks'])
                        result['maker_entry_price'] = maker_px_r
                        if underlying_r1 is not None:
                            result['underlying_r1'] = underlying_r1

                        if symbol in ci_signals_map:
                            ci_sig = ci_signals_map[symbol]
                            try:
                                ci_ref_sp = float(result.get('spot') or spot)
                                c_ask_px = maker_px_r if (sniper_active and maker_px_r > 0.0) else float(result.get('ask') or 0.0)
                                _attach_ci_repricing(
                                    result,
                                    symbol,
                                    ci_sig,
                                    spot_px=ci_ref_sp,
                                    entry_px=c_ask_px,
                                    dte_val=float(days),
                                    iv_val=float(result.get('iv') or (result.get('greeks') or {}).get('iv') or 0.35),
                                    q_div_val=q_div_sym,
                                )
                            except Exception as exc_ci_opt:
                                LOG.debug('options_worker CI option repricing skipped for %s: %s', symbol, exc_ci_opt)
                        else:
                            result.pop('ci_option_fair_value', None)
                            result.pop('ci_option_ev_usd', None)
                            result.pop('ci_effective_weight', None)
                            result.pop('ci_directional_weight', None)
                            result.pop('ci_brier_skill', None)
                        greeks=result.get('greeks') or {}
                        iv_g=greeks.get('iv') if greeks.get('iv') is not None else result.get('iv')
                        delta_g=greeks.get('delta')
                        valid_greeks=(iv_g is not None and delta_g is not None and float(iv_g)>0.0 and 0.20<=abs(float(delta_g))<=0.85)
                        if valid_greeks:
                            surface_inputs.append(result)
                        if sniper_active:
                            ticks_r = result['min_ticks']
                            tick_sz_r = float(ticks_r.get('below_tick', 0.01) if c_ask_px_r < float(ticks_r.get('cutoff_price', 3.00)) else ticks_r.get('above_tick', 0.05))
                            two_tick_liq = (
                                0.85 <= c_ask_px_r <= 2.50
                                and (c_ask_px_r - c_bid_px_r) <= 2.0 * tick_sz_r + 1e-6
                                and result['spread_fraction'] <= float(self.control.get('sniper_two_tick_max_spread_pct', 0.075))
                            )
                            max_liq_sp = (
                                float(self.control.get('sniper_catalyst_max_spread_pct', 0.065))
                                if abs(float(cat_net_map.get(symbol, 0.0))) >= 0.65
                                else float(self.control.get('sniper_maker_max_spread_pct', 0.060))
                            )
                            sp_liq_ok = (result['spread_fraction'] <= max_liq_sp) or two_tick_liq
                        else:
                            sp_liq_ok = result['spread_fraction'] <= self.cfg['option_max_spread_fraction']
                        good=(
                            sp_liq_ok and
                            result['open_interest']>=self.cfg['option_min_open_interest'] and
                            valid_greeks
                        )
                        result['liquidity_qualified']=good
                        result['discovery_source'] = 'dynamic_discovery' if symbol in dyn_syms_set else 'core'
                        result['theme'] = resolve_symbol_cluster(symbol, self.control)
                        iv_crush_veto_r = _apply_earnings_iv_crush_veto(result, symbol, days, float(cat_net_map.get(symbol, 0.0)))
                        stale_prev_gpu_r = bool(instrument['id'] in prev_gpu_map and prev_gpu_fresh_ok and pg_gpu_stale)
                        if is_held_inst and not good:
                            result['held_only_monitor'] = True
                            result['execution_eligible'] = False
                        else:
                            result.pop('held_only_monitor', None)
                            # P0-1: Always evaluate eligibility/sizing FIRST on freshly quoted contracts so
                            # `position_budget_fit` & `effective_min_outlay` stay populated for GPU enrichment
                            # and overnight gap playbook even when halted/vetoed, while keeping execution blocked.
                            _elig_r = _eval_eligibility(result, symbol)
                            result['execution_eligible'] = False if (ledger_halted or iv_crush_veto_r or stale_prev_gpu_r) else _elig_r
                        if instrument['id'] in prev_gpu_map and prev_gpu_fresh_ok:
                            for pk, pv in prev_gpu_map[instrument['id']].items():
                                if result.get(pk) is None and pv is not None:
                                    result[pk] = pv
                            if result.get('gpu_mc_price') is not None and float(result['gpu_mc_price']) < live_intr_r:
                                result['gpu_mc_price'] = round(max(float(result['gpu_mc_price']), live_intr_r), 4)
                                result['gpu_ref_spot'] = round(float(spot), 4)
                        if not (is_held_inst and instrument['id'] in prev_gpu_map):
                            pending_quote_writes.append((instrument['id'], result, result.get('observed_at') or utcnow()))
                        if good or is_held_inst:
                            if good:
                                qualified+=1
                            reports.append(result)
            except Exception as exc:
                err_msg = type(exc).__name__+': '+str(exc)[:160]
                held_syms_opt = {
                    s for s, p in (acct_state.get('positions') or {}).items()
                    if float((p or {}).get('quantity', 0) or 0) > 0
                }
                if (
                    ('Broker rejected tool request: get_equity_quotes' in str(exc) or 'Inactive or untraded instrument' in str(exc))
                    and symbol not in held_syms_opt
                ):
                    try:
                        with self.store.transaction() as c_del:
                            c_del.execute('DELETE FROM universe WHERE symbol=?', (symbol,))
                            c_del.execute('DELETE FROM equity_research WHERE symbol=?', (symbol,))
                        rej_map = dict(self.store.get('rejections', {}) or {})
                        rej_map[symbol] = 'inactive_or_untraded_instrument'
                        self.store.set('rejections', rej_map)
                    except Exception:
                        pass
                else:
                    errors[symbol]=err_msg
        t_db_q0 = time.perf_counter()
        if pending_quote_writes:
            if hasattr(self.store, 'research_batch'):
                self.store.research_batch('option_research', pending_quote_writes)
            else:
                for p_cid, p_res, p_ts in pending_quote_writes:
                    self.store.research('option_research', p_cid, p_res, updated_at=p_ts)
        db_write_ms_accum = (time.perf_counter() - t_db_q0) * 1000.0
        phase_timings_ms['quotes_chains_ms'] = round((time.perf_counter() - t_quotes_start) * 1000.0 - db_write_ms_accum, 2)
        t_merge_start = time.perf_counter()
        merged={r['contract_id']:r for r in reports}
        fresh_cids=set(merged.keys())
        now_dt_utc = datetime.now(timezone.utc)
        max_cache_hours = 2 if is_session_open else 12
        cutoff=(now_dt_utc-timedelta(hours=max_cache_hours)).isoformat()
        with self.store.connect() as c:
            recent_rows=c.execute("SELECT payload, updated_at FROM option_research WHERE updated_at>=? AND payload IS NOT NULL AND payload != '' ORDER BY updated_at DESC LIMIT 1500",(cutoff,)).fetchall()
        for row in recent_rows:
            if not row or not row[0]:continue
            try:r=json.loads(row[0])
            except Exception:continue
            if not isinstance(r,dict):continue
            if not r.get('gpu_priced_at') and any(r.get(gk) is not None for gk in ('gpu_mc_price', 'gpu_mc_pop', 'gpu_pathwise_ev', 'gpu_ref_spot')):
                r_fb_ts = r.get('observed_at') or r.get('quote_at') or (row[1] if len(row) > 1 else None)
                if r_fb_ts:
                    r['gpu_priced_at'] = r_fb_ts
            cid=r.get('contract_id')
            if not cid or cid in merged or not r.get('liquidity_qualified'):continue
            sym_pre_chk = str(r.get('symbol') or '')
            if is_opt_centric_w and opt_core_cfg and sym_pre_chk not in active_scan_set:
                continue
            if float(r.get('spot') or 0.0) < 5.0:
                continue
            exp_s = str(r.get('expiration_date') or r.get('expiration') or '')
            if exp_s and exp_s < today.isoformat():
                continue
            obs_s = str(r.get('observed_at') or r.get('quote_at') or '')
            if obs_s:
                try:
                    obs_dt = parse_timestamp(obs_s)
                    if (now_dt_utc - obs_dt).total_seconds() > max_cache_hours * 3600:
                        continue
                except Exception:
                    pass
            q_at_s = str(r.get('quote_at') or '')
            if is_session_open and q_at_s:
                try:
                    q_dt = parse_timestamp(q_at_s)
                    if (now_dt_utc - q_dt).total_seconds() > 6 * 3600:
                        continue
                except Exception:
                    pass
            if float(r.get('bid') or 0.0) <= 0.0:continue
            greeks = r.get('greeks') or {}
            iv_g = greeks.get('iv') if greeks.get('iv') is not None else r.get('iv')
            delta_g = greeks.get('delta')
            if iv_g is None or delta_g is None or float(iv_g) <= 0.0:
                continue
            abs_delta = abs(float(delta_g))
            if not (0.20 <= abs_delta <= 0.85):
                continue
            zero_scen = float((r.get('expiration_scenario_pnl') or {}).get('0.0') or 0.0)
            if abs_delta < 0.48 and zero_scen > 0.0:
                continue
            sym_r = str(r.get('symbol') or '')
            if 'min_ticks' not in r or not r.get('min_ticks'):
                if sym_r.upper() in ALL_PRICE_PENNY_SYMBOLS:
                    r['min_ticks'] = {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00}
                    r['penny_pilot'] = True
                elif sym_r in self.control.get('options_core_universe', []):
                    r['min_ticks'] = {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}
                    r['penny_pilot'] = True
                else:
                    r['min_ticks'] = {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
                    r['penny_pilot'] = False
            if 'maker_entry_price' not in r or not r.get('maker_entry_price'):
                r['maker_entry_price'] = compute_stage1_maker_price(float(r.get('bid') or 0.0), float(r.get('ask') or 0.0), r.get('min_ticks'))
            r['discovery_source'] = 'dynamic_discovery' if sym_r in dyn_syms_set else 'core'
            r['theme'] = resolve_symbol_cluster(sym_r, self.control)
            dte_m = float(r.get('dte_days') if r.get('dte_days') is not None else (max(0, (datetime.fromisoformat(exp_s[:10]).date() - today).days) if exp_s else 14.0))
            if sym_r in ci_signals_map:
                try:
                    ci_sig_m = ci_signals_map[sym_r]
                    q_div_m = float(r.get('dividend_yield') if r.get('dividend_yield') is not None else div_yield_map.get(sym_r, 0.0) or 0.0)
                    r['dividend_yield'] = round(q_div_m, 6)
                    ci_ref_sp_m = float(r.get('spot') or 0.0)
                    entry_m_ref = float(r.get('maker_entry_price') or r.get('ask') or 0.0) if sniper_active else float(r.get('ask') or 0.0)
                    _attach_ci_repricing(
                        r,
                        sym_r,
                        ci_sig_m,
                        spot_px=ci_ref_sp_m,
                        entry_px=entry_m_ref,
                        dte_val=dte_m,
                        iv_val=float(iv_g),
                        q_div_val=q_div_m,
                    )
                except Exception:
                    pass
            else:
                r.pop('ci_option_fair_value', None)
                r.pop('ci_option_ev_usd', None)
                r.pop('ci_effective_weight', None)
                r.pop('ci_directional_weight', None)
                r.pop('ci_brier_skill', None)
            iv_crush_veto_m = _apply_earnings_iv_crush_veto(r, sym_r, dte_m, float(cat_net_map.get(sym_r, 0.0)))
            prior_cal_ev = {ck: r[ck] for ck in ('calibrated_ev_usd', 'calibrated_expected_ev_usd', 'calibrated_position_ev_usd', 'calibrated_expected_return') if ck in r and r[ck] is not None}
            # P0-1: Always evaluate eligibility/sizing FIRST so `position_budget_fit` & `effective_min_outlay`
            # remain populated while halted (preventing `gpu_enriched = 0` and uncalibrated overnight playbooks),
            # while strictly forcing `execution_eligible = False` whenever halted/vetoed/held_only_monitor.
            _elig_m = _eval_eligibility(r, sym_r)
            r['execution_eligible'] = False if (ledger_halted or iv_crush_veto_m or r.get('held_only_monitor')) else _elig_m
            for ck, cv in prior_cal_ev.items():
                if r.get(ck) is None and cv is not None:
                    r[ck] = cv
            merged[cid]=r
        all_candidates=list(merged.values())
        corridor_cap = max(250.0, std_candidate_budget)
        corridor_floor = 100.0
        recently_sold_syms = set()
        try:
            import sqlite3
            from contextlib import closing
            for o in (acct_state.get('orders') or []):
                if o.get('side') == 'sell' and o.get('state') == 'filled' and o.get('symbol'):
                    ts_s = o.get('last_transaction_at') or o.get('updated_at') or o.get('created_at') or ''
                    if ts_s:
                        try:
                            dt_o = parse_timestamp(ts_s)
                            if (now_dt_utc - dt_o).total_seconds() < 86400:
                                recently_sold_syms.add(o['symbol'])
                        except Exception:
                            pass
            mem_db_path = self.root / 'database/trading_memory.db'
            if mem_db_path.exists():
                cutoff_dt_24h = now_dt_utc - timedelta(hours=24)
                cutoff_24h_sql = cutoff_dt_24h.strftime('%Y-%m-%dT%H:%M:%S')

                def _ts_in_24h(raw_ts):
                    if not raw_ts:
                        return False
                    try:
                        return parse_timestamp(str(raw_ts)).astimezone(timezone.utc) >= cutoff_dt_24h
                    except ValueError:
                        try:
                            return parse_timestamp(str(raw_ts).strip() + '+00:00').astimezone(timezone.utc) >= cutoff_dt_24h
                        except Exception:
                            return True
                    except Exception:
                        return True

                with closing(sqlite3.connect(f'file:{mem_db_path.as_posix()}?mode=ro', uri=True, timeout=30.0)) as mconn:
                    mconn.execute('PRAGMA busy_timeout=30000;')
                    mcur = mconn.cursor()
                    tables = {r[0] for r in mcur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    if 'trades' in tables:
                        for s_sym, s_ts in mcur.execute(
                            "SELECT symbol, created_at FROM trades WHERE LOWER(COALESCE(side,''))='sell' "
                            "AND LOWER(COALESCE(status,'filled')) IN ('filled','executed','closed') "
                            "AND REPLACE(REPLACE(COALESCE(created_at,''), ' ', 'T'), 'Z', '+00:00') >= ?",
                            (cutoff_24h_sql,)
                        ).fetchall():
                            if s_sym and _ts_in_24h(s_ts):
                                recently_sold_syms.add(str(s_sym))
                    if 'options_trades' in tables:
                        for s_sym, s_cl, s_cr in mcur.execute(
                            "SELECT symbol, closed_at, created_at FROM options_trades WHERE LOWER(COALESCE(status,'filled')) IN ('filled','executed','closed') "
                            "AND ((closed_at IS NOT NULL AND REPLACE(REPLACE(closed_at, ' ', 'T'), 'Z', '+00:00') >= ?) "
                            "OR ((LOWER(COALESCE(side,''))='sell' OR LOWER(COALESCE(position_effect,''))='close') "
                            "AND REPLACE(REPLACE(COALESCE(created_at,''), ' ', 'T'), 'Z', '+00:00') >= ?))",
                            (cutoff_24h_sql, cutoff_24h_sql)
                        ).fetchall():
                            if s_sym and (_ts_in_24h(s_cl) or _ts_in_24h(s_cr)):
                                recently_sold_syms.add(str(s_sym))
        except Exception as exc_cd:
            LOG.debug('options_worker 24h anti-churn check skipped: %s', exc_cd)
        from .risk import check_discovery_veto
        _pre_ps_opt_map = {}
        if bool(self.control.get('pattern_shape_autonomy_enabled', False)):
            try:
                from .pattern_shape_engine import (
                    compute_pattern_shape_option_overlay as _pre_ps_ov,
                    scan_pattern_shape_signals as _pre_ps_scan,
                )
                _pre_ps_syms = sorted({str(c.get('symbol') or '').upper() for c in all_candidates if c.get('symbol')} | {'SPY', 'QQQ'})
                _pre_ps_q = {}
                for c_ps in all_candidates:
                    s_ps = str(c_ps.get('symbol') or '').upper()
                    sp_ps = float(c_ps.get('spot') or 0.0)
                    if s_ps and sp_ps > 0.0 and s_ps not in _pre_ps_q:
                        _pre_ps_q[s_ps] = {'last_trade_price': sp_ps, 'bid': sp_ps, 'ask': sp_ps}
                _pre_ps_res = _pre_ps_scan(
                    self.root / 'database/discovery.db',
                    symbols=_pre_ps_syms,
                    live_quotes=_pre_ps_q,
                    config=self.control,
                )
                _pre_ps_opt_map = _pre_ps_res.get('option_signals_by_symbol') or {}
            except Exception:
                _pre_ps_opt_map = {}
        veto_cache = {}
        for r in all_candidates:
            sym_r = r.get('symbol') or ''
            type_r = r.get('type') or r.get('option_type') or 'call'
            if _pre_ps_opt_map and sym_r.upper() in _pre_ps_opt_map:
                _ov_r = _pre_ps_ov(_pre_ps_opt_map[sym_r.upper()], type_r)
                r['pattern_shape_kind'] = _ov_r['pattern_kind']
                r['pattern_shape_family'] = _ov_r['pattern_family']
                r['pattern_shape_score'] = _ov_r['pattern_score']
                r['pattern_shape_aligned'] = bool(_ov_r['aligned'])
                r['pattern_shape_countertrend_override'] = bool(_ov_r['allow_countertrend_override'])
                if _ov_r['allow_countertrend_override'] and r.get('rejection_reason') in (
                    'countertrend_r1_falling_knife', 'intraday_option_falling_knife', 'opposing_ci_rank_direction'
                ):
                    r['pre_gpu_qualified'] = bool(r.get('position_budget_fit') and r.get('cash_backed_fit') and r.get('liquidity_qualified', True))
                    r['is_sweet_spot_manifold'] = True
                    r.pop('rejection_reason', None)
            vk = (sym_r, type_r)
            if vk not in veto_cache:
                veto_cache[vk] = bool(check_discovery_veto(self.ledger.path, sym_r, option_type=type_r)) if hasattr(self.ledger, 'path') else False
            is_blocked_r = (sym_r in recently_sold_syms) or veto_cache[vk]
            r['cooldown_or_veto_blocked'] = is_blocked_r
            if is_blocked_r:
                r['execution_eligible'] = False
                r['pre_gpu_qualified'] = False
        all_candidates.sort(key=lambda r:(
            not r.get('cooldown_or_veto_blocked', False),
            r.get('contract_id') in fresh_cids,
            bool(r.get('pattern_shape_aligned', False)),
            r.get('pre_gpu_qualified', False),
            r.get('is_sweet_spot_manifold', False),
            r.get('symbol') in active_scan_set,
            corridor_floor <= float(r.get('effective_min_outlay') or r.get('long_maximum_loss_before_fees') or 0) <= corridor_cap,
            (abs(float(r.get('underlying_r1') or 0.0)) - float(r.get('option_exhaustion_penalty') or 0.0)) if sniper_active else ((r.get('historical_replay_mean_pnl') or 0) >= 5.0),
            not r.get('is_short_lived',False),
            -float(r.get('spread_fraction') or 1.0) if sniper_active else (r.get('historical_replay_mean_pnl') or -1e100)
        ),reverse=True)
        phase_timings_ms['merge_filter_ms'] = round((time.perf_counter() - t_merge_start) * 1000.0, 2)
        t_gpu_start = time.perf_counter()
        gpu_enriched=0
        cands_for_gpu=[]
        written_held_cids=set()
        pending_gpu_writes=[]
        cuda_vram_allocated_mb = 0.0
        cuda_vram_reserved_mb = 0.0
        cb_tripped = bool(ledger_halted)
        try:
            import sys
            camp_dir=str(self.root/'Options_Trading_Campaign')
            if camp_dir not in sys.path:sys.path.append(camp_dir)
            from risk_guard import OptionsRiskGuard
            pricer = self._get_or_create_pricer()
            seen_surf_cids = {str(c.get('contract_id')) for c in all_candidates if isinstance(c, dict) and c.get('contract_id')}
            surface_pool = list(all_candidates) + [
                sc for sc in surface_inputs
                if isinstance(sc, dict) and sc.get('contract_id') and str(sc['contract_id']) not in seen_surf_cids
            ]
            risk_marks_state=self.ledger.get('risk_marks') or {}
            halt_state=self.ledger.get('halt')
            live_day_pnl=float(risk_marks_state.get('day_pnl') or 0.0) if isinstance(risk_marks_state, dict) else 0.0
            daily_loss_frac=float(self.control.get('daily_loss_fraction', 0.05))
            loss_anchor = (float(risk_marks_state.get('day_start') or 0.0) if isinstance(risk_marks_state, dict) else 0.0) or eq
            dyn_daily_loss_limit=-(loss_anchor * daily_loss_frac) if loss_anchor > 0.0 else -150.0
            ledger_halted = bool(halt_state) or (loss_anchor > 0.0 and live_day_pnl <= dyn_daily_loss_limit)
            rguard=OptionsRiskGuard(
                max_capital=max(1000.0,hard_liq_cap),
                cash_balance=max(research_bp,100.0),
                max_debit_clamp=corridor_cap,
                daily_loss_limit=dyn_daily_loss_limit,
            )
            rguard.daily_realized_pnl=live_day_pnl
            if halt_state:
                halt_msg=str((halt_state.get('reasons') or [halt_state.get('reason') or 'Ledger halt'])[0]) if isinstance(halt_state, dict) else 'Ledger halt'
                rguard.halt_reason=halt_msg
                rguard.is_halted=True
                if hasattr(rguard, 'circuit_breaker_active'):
                    rguard.circuit_breaker_active=True
                if hasattr(rguard, 'circuit_breaker_reason'):
                    rguard.circuit_breaker_reason=halt_msg
            cb_tripped = bool(rguard.check_circuit_breakers()[0]) or bool(getattr(rguard, 'is_halted', False)) or bool(ledger_halted)

            valid_cands = []
            batch_specs = []
            # Cap GPU batch at 48 strictly for position_budget_fit + held contracts (never wasting VRAM on unaffordable chains)
            gpu_batch_cap = int(self.control.get('sniper_gpu_batch_cap', 48)) if sniper_active else int(self.control.get('options_gpu_batch_cap', 48))
            gpu_batch_cap = max(1, min(64, gpu_batch_cap))
            def _is_fresh_for_gpu(cand_obj) -> bool:
                cid_f = cand_obj.get('contract_id')
                if cid_f in fresh_cids or not is_session_open:
                    return True
                obs_f = str(cand_obj.get('observed_at') or cand_obj.get('quote_at') or '')
                if not obs_f:
                    return False
                try:
                    return (now_dt_utc - parse_timestamp(obs_f)).total_seconds() <= 180.0
                except Exception:
                    return False

            held_first = [c for c in all_candidates if c.get('contract_id') in held_opt_cids]
            affordable_cands = [
                c for c in all_candidates
                if c.get('contract_id') not in held_opt_cids
                and bool(c.get('position_budget_fit'))
                and _is_fresh_for_gpu(c)
            ]
            cands_for_gpu = list(held_first)
            seen_gpu_cids = {c.get('contract_id') for c in cands_for_gpu if c.get('contract_id')}
            target_gpu_cap = max(gpu_batch_cap, len(held_first))
            max_per_sym_pass1 = max(1, int(self.control.get('options_gpu_max_per_symbol_pass1', 4) or 4))
            sym_gpu_counts = {}
            for c_h in cands_for_gpu:
                sh = str(c_h.get('symbol') or '').upper()
                if sh:
                    sym_gpu_counts[sh] = sym_gpu_counts.get(sh, 0) + 1
            # Pass 0: prioritize up to 2 fresh affordable contracts per live dynamic-discovery symbol
            # alongside top core symbols (balancing Call & Put when available)
            if dyn_syms_set and len(cands_for_gpu) < target_gpu_cap:
                dyn_reserve_per_sym = min(max_per_sym_pass1, 2)
                for d_sym in dyn_syms:
                    if len(cands_for_gpu) >= target_gpu_cap:
                        break
                    d_pool = [
                        c for c in affordable_cands
                        if str(c.get('symbol') or '').upper() == d_sym and c.get('contract_id') and c.get('contract_id') not in seen_gpu_cids
                    ]
                    if not d_pool:
                        continue
                    picked_d = []
                    picked_types = set()
                    # Prefer directional diversity (1 call + 1 put if both exist), else top 2
                    for cand_d in d_pool:
                        if len(picked_d) >= dyn_reserve_per_sym:
                            break
                        dt = str(cand_d.get('type') or '').lower()
                        if dt not in picked_types:
                            picked_d.append(cand_d)
                            picked_types.add(dt)
                    for cand_d in d_pool:
                        if len(picked_d) >= dyn_reserve_per_sym:
                            break
                        if cand_d not in picked_d:
                            picked_d.append(cand_d)
                    for cand_d in picked_d:
                        if len(cands_for_gpu) >= target_gpu_cap:
                            break
                        cid_d = cand_d.get('contract_id')
                        if cid_d and cid_d not in seen_gpu_cids:
                            cands_for_gpu.append(cand_d)
                            seen_gpu_cids.add(cid_d)
                            sym_gpu_counts[d_sym] = sym_gpu_counts.get(d_sym, 0) + 1
            deferred_aff = []
            # Pass 1: cap <= 4 contracts per symbol so volatile movers cannot starve the other core chains
            for c_aff in affordable_cands:
                if len(cands_for_gpu) >= target_gpu_cap:
                    break
                cid_aff = c_aff.get('contract_id')
                if not cid_aff or cid_aff in seen_gpu_cids:
                    continue
                sym_aff = str(c_aff.get('symbol') or '').upper()
                if sym_aff and sym_gpu_counts.get(sym_aff, 0) >= max_per_sym_pass1:
                    deferred_aff.append(c_aff)
                    continue
                cands_for_gpu.append(c_aff)
                seen_gpu_cids.add(cid_aff)
                if sym_aff:
                    sym_gpu_counts[sym_aff] = sym_gpu_counts.get(sym_aff, 0) + 1
            # Pass 2: backfill any remaining slots up to target_gpu_cap
            for c_def in deferred_aff:
                if len(cands_for_gpu) >= target_gpu_cap:
                    break
                cid_def = c_def.get('contract_id')
                if cid_def and cid_def not in seen_gpu_cids:
                    cands_for_gpu.append(c_def)
                    seen_gpu_cids.add(cid_def)
            if isinstance(held_opt_raw, dict):
                acct_quotes_map = acct_snapshot.get('quotes') or {}
                for h_cid, h_pos in held_opt_raw.items():
                    if not h_cid or h_cid in seen_gpu_cids or not isinstance(h_pos, dict) or float(h_pos.get('quantity') or 0.0) <= 0:
                        continue
                    base_hc = {'contract_id': h_cid, 'held_only_monitor': True, 'liquidity_qualified': False, 'execution_eligible': False}
                    try:
                        with self.store.connect() as c_h:
                            h_row = c_h.execute("SELECT payload FROM option_research WHERE contract_id = ?", (h_cid,)).fetchone()
                        if h_row and h_row[0]:
                            parsed_h = json.loads(h_row[0])
                            if isinstance(parsed_h, dict):
                                base_hc.update(parsed_h)
                                base_hc['held_only_monitor'] = not bool(parsed_h.get('liquidity_qualified'))
                                if base_hc['held_only_monitor']:
                                    base_hc['execution_eligible'] = False
                    except Exception:
                        pass
                    h_sym = str(h_pos.get('symbol') or base_hc.get('symbol') or '')
                    uq_h = acct_quotes_map.get(h_sym) or {}
                    h_spot = float(
                        uq_h.get('last_trade_price')
                        or (((float(uq_h.get('bid') or 0.0) + float(uq_h.get('ask') or 0.0)) / 2.0) if (uq_h.get('bid') and uq_h.get('ask')) else 0.0)
                        or base_hc.get('spot')
                        or h_pos.get('strike_price')
                        or 0.0
                    )
                    h_strike = float(h_pos.get('strike_price') or base_hc.get('strike') or 0.0)
                    h_bid = float(h_pos.get('bid') or base_hc.get('bid') or 0.0)
                    h_ask = float(h_pos.get('ask') or base_hc.get('ask') or h_pos.get('mark_price') or h_pos.get('average_premium') or 0.0)
                    h_iv = float(h_pos.get('iv') or (base_hc.get('greeks') or {}).get('iv') or base_hc.get('iv') or 0.35)
                    if h_sym and h_strike > 0 and h_spot > 0 and h_ask > 0:
                        base_hc.update({
                            'contract_id': h_cid,
                            'symbol': h_sym,
                            'strike': h_strike,
                            'spot': round(h_spot, 4),
                            'bid': round(h_bid, 4),
                            'ask': round(h_ask, 4),
                            'expiration': str(h_pos.get('expiration_date') or base_hc.get('expiration') or ''),
                            'type': str(h_pos.get('option_type') or base_hc.get('type') or 'put').lower(),
                            'iv': h_iv,
                            'greeks': {
                                **(base_hc.get('greeks') or {}),
                                'iv': h_iv,
                                'delta': h_pos.get('delta') if h_pos.get('delta') is not None else (base_hc.get('greeks') or {}).get('delta'),
                                'gamma': h_pos.get('gamma') if h_pos.get('gamma') is not None else (base_hc.get('greeks') or {}).get('gamma'),
                                'theta': h_pos.get('theta') if h_pos.get('theta') is not None else (base_hc.get('greeks') or {}).get('theta'),
                                'vega': h_pos.get('vega') if h_pos.get('vega') is not None else (base_hc.get('greeks') or {}).get('vega'),
                            },
                            'observed_at': utcnow(),
                        })
                        cands_for_gpu.append(base_hc)
                        seen_gpu_cids.add(h_cid)
            if 'get_option_historicals' in getattr(self.broker, 'schemas', {}):
                try:
                    hist_cand_targets = [
                        c for c in (
                            [x for x in cands_for_gpu if x.get('contract_id') in held_opt_cids]
                            + [x for x in cands_for_gpu if x.get('contract_id') not in held_opt_cids and x.get('contract_realized_vol') is None]
                        )
                        if c.get('contract_id')
                    ][:20]
                    opt_hist_start = (datetime.now(timezone.utc) - timedelta(days=6)).strftime('%Y-%m-%dT%H:%M:%SZ')
                    cand_by_cid = {str(c['contract_id']): c for c in hist_cand_targets}
                    cid_list_h = list(cand_by_cid.keys())
                    for oh_off in range(0, len(cid_list_h), 10):
                        oh_chunk = cid_list_h[oh_off:oh_off + 10]
                        if not oh_chunk:
                            continue
                        oh_res = self.broker.call('get_option_historicals', {
                            'instrument_ids': oh_chunk,
                            'start_time': opt_hist_start,
                        }) or {}
                        for oh_item in (oh_res.get('results') or oh_res.get('historicals') or []):
                            if not isinstance(oh_item, dict):
                                continue
                            oh_cid = str(oh_item.get('instrument_id') or oh_item.get('id') or '')
                            if oh_cid in cand_by_cid:
                                oh_metrics = compute_option_historicals_metrics(
                                    oh_item.get('bars') or oh_item.get('data_points') or [],
                                    interval=oh_item.get('interval') or oh_res.get('interval'),
                                )
                                if oh_metrics:
                                    cand_by_cid[oh_cid].update(oh_metrics)
                except Exception as exc_oh:
                    errors['option_historicals'] = type(exc_oh).__name__ + ': ' + str(exc_oh)[:100]
            # Refresh underlying spots right before IV smile fit & CUDA pricing so smile_manifold & gpu_ref_spot are < 5s fresh
            fresh_gpu_spots = {}
            t_pre_gpu_eq0 = time.perf_counter()
            pre_gpu_spot_min_age = float(self.cfg.get('pre_gpu_spot_refresh_min_age_seconds', 2.0))
            gpu_batch_syms = list(dict.fromkeys(str(c.get('symbol') or '').strip().upper() for c in cands_for_gpu if c.get('symbol')))
            missing_pre_gpu_syms = [s_g for s_g in gpu_batch_syms if s_g not in batched_eq_quotes]
            eq_quote_elapsed_s = time.perf_counter() - t_eq_batch_mono
            from .service import normalize_equity_quote as _norm_eq_pre_gpu

            def _extract_eq_spot_pre_gpu(raw_q_obj):
                fg_norm = _norm_eq_pre_gpu(raw_q_obj)
                fg_sp = (fg_norm['bid'] + fg_norm['ask']) / 2.0
                if not is_session_open or (fg_norm['ask'] - fg_norm['bid']) / max(fg_sp, 0.01) > 0.008:
                    fg_last = finite(raw_q_obj.get('last_trade_price')) or finite(raw_q_obj.get('previous_close'))
                    if fg_last and fg_last > 0.0:
                        fg_sp = fg_last
                return float(fg_sp) if (fg_sp and fg_sp > 0.0) else None

            refresh_targets = gpu_batch_syms if (gpu_batch_syms and eq_quote_elapsed_s >= pre_gpu_spot_min_age) else missing_pre_gpu_syms
            if not (gpu_batch_syms and eq_quote_elapsed_s >= pre_gpu_spot_min_age):
                # Warm fast loop (<2s since batched_eq_quotes): still update merged DB candidates using fresh batched_eq_quotes
                for s_g in gpu_batch_syms:
                    if s_g in batched_eq_quotes:
                        try:
                            sp_b = _extract_eq_spot_pre_gpu(batched_eq_quotes[s_g])
                            if sp_b is not None:
                                fresh_gpu_spots[s_g] = sp_b
                        except Exception:
                            pass
            if refresh_targets:
                for fg_off in range(0, len(refresh_targets), 20):
                    fg_chunk = refresh_targets[fg_off:fg_off + 20]
                    if not fg_chunk:
                        continue
                    try:
                        fg_res = self.broker.call('get_equity_quotes', {'symbols': fg_chunk}) or {}
                    except Exception:
                        continue
                    for fg_row in (fg_res.get('results') or []):
                        try:
                            if not isinstance(fg_row, dict):
                                continue
                            fg_inner = fg_row.get('quote') if isinstance(fg_row.get('quote'), dict) else fg_row
                            if not isinstance(fg_inner, dict):
                                continue
                            fg_sym = str(fg_inner.get('symbol') or fg_row.get('symbol') or '').strip().upper()
                            if not fg_sym and len(fg_chunk) == 1:
                                fg_sym = fg_chunk[0]
                            if not fg_sym:
                                continue
                            fg_sp = _extract_eq_spot_pre_gpu(fg_inner)
                            if fg_sp is not None:
                                fresh_gpu_spots[fg_sym] = fg_sp
                        except Exception:
                            continue
            phase_timings_ms['pre_gpu_spot_ms'] = round((time.perf_counter() - t_pre_gpu_eq0) * 1000.0, 2)
            # Propagate fresh spots onto surface_pool BEFORE fitting IV smile manifold & Breeden-Litzenberger Q density
            if fresh_gpu_spots:
                for sp_c in surface_pool:
                    if isinstance(sp_c, dict):
                        s_u = str(sp_c.get('symbol') or '').strip().upper()
                        if s_u in fresh_gpu_spots:
                            sp_c['spot'] = round(float(fresh_gpu_spots[s_u]), 4)
            try:
                smile_manifold = pricer.fit_iv_smile_manifold(surface_pool, risk_free_rate=0.045, dividend_yields=div_yield_map)
            except TypeError:
                smile_manifold = pricer.fit_iv_smile_manifold(surface_pool, risk_free_rate=0.045)
            cos_smile_map = {}
            if hasattr(pricer, 'compute_cos_smile_edge'):
                try:
                    cos_smile_map = pricer.compute_cos_smile_edge(
                        surface_pool,
                        risk_free_rate=0.045,
                        dividend_yields=div_yield_map,
                    ) or {}
                except Exception as exc_cos:
                    LOG.debug('options_worker COS smile edge skipped: %s', exc_cos)
            bl_pq_map = {}
            if bool(self.control.get('bl_pq_divergence_enabled', True)) and ci_signals_map:
                try:
                    bl_pq_map = compute_breeden_litzenberger_pq_divergence(
                        surface_pool,
                        ci_signals_map,
                        risk_free_rate=0.045,
                        dividend_yields=div_yield_map,
                    )
                except Exception as exc_bl:
                    LOG.debug('options_worker Breeden-Litzenberger P/Q skipped: %s', exc_bl)
            dossiers_enabled_gpu = bool(self.control.get('downtime_llm_dossiers_enabled', True))
            dossiers_gpu_map = {}
            if dossiers_enabled_gpu:
                try:
                    _raw_dg = (self.ledger.get('weekend_symbol_dossiers') or {}) if hasattr(self.ledger, 'get') else {}
                    if isinstance(_raw_dg, dict):
                        _inner_dg = _raw_dg.get('symbols') or _raw_dg.get('dossiers') or _raw_dg
                        if isinstance(_inner_dg, dict):
                            dossiers_gpu_map = {str(k).strip().upper(): v for k, v in _inner_dg.items() if isinstance(v, dict)}
                except Exception:
                    dossiers_gpu_map = {}
            _reg_p_bull = float(macro_reg_w.get('p_bull') or 0.33) if isinstance(macro_reg_w, dict) else 0.33
            _reg_p_bear = float(macro_reg_w.get('p_bear') or 0.33) if isinstance(macro_reg_w, dict) else 0.33
            _hmm_ns = (macro_reg_w.get('hmm_next_session_probs') or {}) if isinstance(macro_reg_w, dict) else {}
            _hmm_bull = float(_hmm_ns.get('BULL_EXPANSION') if _hmm_ns.get('BULL_EXPANSION') is not None else _reg_p_bull)
            _hmm_bear = float(_hmm_ns.get('BEAR_DEFENSIVE') if _hmm_ns.get('BEAR_DEFENSIVE') is not None else _reg_p_bear)
            _reg_net_prior = 0.65 * (_reg_p_bull - _reg_p_bear) + 0.35 * (_hmm_bull - _hmm_bear)
            _regime_mu_prior = max(-0.055, min(0.055, _reg_net_prior * 0.055))
            # Operation Fast and Hard: Causal pattern/shape signal scan for GPU drift & mean-reversion alignment
            pattern_opt_signals = {}
            if bool(self.control.get('pattern_shape_autonomy_enabled', False)):
                try:
                    from .pattern_shape_engine import (
                        compute_pattern_shape_option_overlay as _ps_opt_overlay,
                        scan_pattern_shape_signals as _scan_ps_opt,
                    )
                    _ps_live_q = {
                        str(k).upper(): {'last_trade_price': float(v), 'bid': float(v), 'ask': float(v)}
                        for k, v in (fresh_gpu_spots or {}).items()
                        if v and float(v) > 0.0
                    }
                    _ps_scan = _scan_ps_opt(
                        self.root / 'database/discovery.db',
                        symbols=sorted({str(c.get('symbol') or '').upper() for c in cands_for_gpu if c.get('symbol')} | {'SPY', 'QQQ'}),
                        live_quotes=_ps_live_q,
                        config=self.control,
                    )
                    pattern_opt_signals = _ps_scan.get('option_signals_by_symbol') or {}
                except Exception as _exc_ps_opt:
                    LOG.debug('options_worker pattern_shape scan skipped: %s', _exc_ps_opt)
                    pattern_opt_signals = {}
            for cand in cands_for_gpu:
                c_strike=float(cand.get('strike') or 0.0)
                c_sym=str(cand.get('symbol') or '')
                if c_sym.upper() in fresh_gpu_spots:
                    c_spot = float(fresh_gpu_spots[c_sym.upper()])
                    cand['spot'] = round(c_spot, 4)
                else:
                    c_spot=float(cand.get('spot') or c_strike)
                c_div_meta = div_meta_map.get(c_sym) or {}
                c_div_q = float(cand.get('dividend_yield') if cand.get('dividend_yield') is not None else div_yield_map.get(c_sym, 0.0) or 0.0)
                cand['dividend_yield'] = round(c_div_q, 6)
                if c_div_meta.get('ex_dividend_date') and not cand.get('ex_dividend_date'):
                    cand['ex_dividend_date'] = c_div_meta['ex_dividend_date']
                if float(c_div_meta.get('dividend_per_share') or 0.0) > 0.0 and not cand.get('dividend_per_share'):
                    cand['dividend_per_share'] = round(float(c_div_meta['dividend_per_share']), 6)
                true_bid = float(cand.get('bid') or 0.0)
                true_ask = float(cand.get('ask') or 0.0)
                is_held_cand_gpu = bool(cand.get('contract_id') in held_opt_cids)
                held_anchor_fill_px = None
                h_meta_c = (held_opt_raw.get(cand['contract_id']) or {}) if (is_held_cand_gpu and isinstance(held_opt_raw, dict)) else {}
                if is_held_cand_gpu and true_ask <= 0.0:
                    true_ask = float(h_meta_c.get('mark_price') or h_meta_c.get('average_premium') or 0.0)
                if is_held_cand_gpu and true_bid <= 0.0 and true_ask > 0.0:
                    true_bid = true_ask
                c_iv=float((cand.get('greeks') or {}).get('iv') or cand.get('iv') or 0.35)
                c_exp=cand.get('expiration_date') or cand.get('expiration')
                raw_cand_dte=cand.get('dte_days')
                try:
                    c_dte=float(max(0,(datetime.fromisoformat(str(c_exp)[:10]).date()-today).days)) if c_exp else (float(raw_cand_dte) if raw_cand_dte is not None else 14.0)
                except Exception:
                    c_dte=float(raw_cand_dte) if raw_cand_dte is not None else 14.0
                c_type=cand.get('type') or cand.get('option_type') or 'call'
                if c_strike>0 and true_ask>0:
                    c_nlp=float(cat_net_map.get(c_sym, 0.0))
                    p_sig=physics_map.get(c_sym) or {}
                    c_fp=float(p_sig.get('fokker_planck_pinn_drift') or 0.0)
                    c_qt=float(p_sig.get('quantum_tunnel_prob') or 0.0)
                    c_rb=float(p_sig.get('rbergomi_vol_burst_prob') or 0.0)
                    fp_ofi_proxy=max(-1.0, min(1.0, c_fp * 5.0 + (0.20 if c_qt >= 0.65 and c_fp > 0 else (-0.20 if c_qt >= 0.65 and c_fp < 0 else 0.0))))
                    l2_info = l2_book_map.get(c_sym.upper()) if isinstance(l2_book_map, dict) else None
                    if isinstance(l2_info, dict) and l2_info.get('obi_5') is not None:
                        real_obi = float(l2_info['obi_5'])
                        c_ofi = max(-1.0, min(1.0, 0.65 * real_obi + 0.35 * fp_ofi_proxy))
                        cand['l2_obi'] = round(real_obi, 4)
                        cand['underlying_obi5'] = round(real_obi, 4)
                        if l2_info.get('microprice'):
                            cand['microprice'] = round(float(l2_info['microprice']), 4)
                    else:
                        c_ofi = fp_ofi_proxy
                    smile_info = smile_manifold.get(str(cand.get('contract_id') or '')) or {}
                    iv_resid = float(smile_info.get('iv_surface_residual') or 0.0)
                    fitted_iv = float(smile_info.get('fitted_iv') or 0.0)
                    if fitted_iv > 0.0 or not cand.get('fitted_iv'):
                        cand['iv_surface_residual'] = round(iv_resid, 5)
                        if fitted_iv > 0.0:
                            cand['fitted_iv'] = round(fitted_iv, 5)
                        cand['skew_slope'] = round(float(smile_info.get('skew_slope') or 0.0), 5)
                        cand['smile_convexity'] = round(float(smile_info.get('smile_convexity') or 0.0), 5)
                    else:
                        iv_resid = float(cand.get('iv_surface_residual') or 0.0)
                        fitted_iv = float(cand.get('fitted_iv') or 0.0)
                    eff_c_nlp = c_nlp
                    h_anchor = None
                    if is_held_cand_gpu:
                        try:
                            from .option_sim_tracker import (
                                get_anchor_exposure_start_ts,
                                get_open_anchor_for_contract,
                                effective_trading_hours_elapsed,
                            )
                            h_anchor = get_open_anchor_for_contract(self.root / 'database/trading_memory.db', str(cand['contract_id']))
                            if isinstance(h_anchor, dict):
                                anchor_nlp_w = float(h_anchor.get('entry_nlp_score') or 0.0)
                                if abs(anchor_nlp_w) >= 0.65 and (eff_c_nlp * anchor_nlp_w) >= -0.05:
                                    _exp_start_w = get_anchor_exposure_start_ts(h_anchor) or utcnow()
                                    _, anchor_mkt_hrs_w = effective_trading_hours_elapsed(_exp_start_w)
                                    sess_decayed_nlp_w = anchor_nlp_w * math.exp(-0.693147 * max(0.0, anchor_mkt_hrs_w) / 6.5)
                                    if (anchor_nlp_w > 0.0 and sess_decayed_nlp_w > eff_c_nlp) or (anchor_nlp_w < 0.0 and sess_decayed_nlp_w < eff_c_nlp):
                                        eff_c_nlp = sess_decayed_nlp_w
                        except Exception:
                            h_anchor = None
                    mu_eff, lambda_eff, mu_j_eff = pricer.condition_parameters(base_mu=0.045, base_lambda=2.0, nlp_sentiment=eff_c_nlp, ofi_norm=c_ofi)
                    if p_sig.get('rough_hurst_h') is not None:
                        cand['rough_hurst_h'] = round(float(p_sig['rough_hurst_h']), 4)
                    if p_sig.get('rough_vol_hurst') is not None:
                        cand['rough_vol_hurst'] = round(float(p_sig['rough_vol_hurst']), 4)
                    if p_sig.get('price_hurst_dfa') is not None:
                        cand['price_hurst_dfa'] = round(float(p_sig['price_hurst_dfa']), 4)
                    if p_sig.get('ising_regime'):
                        cand['ising_regime'] = str(p_sig['ising_regime'])
                    if p_sig.get('lead_lag_bias') is not None:
                        cand['lead_lag_bias'] = round(float(p_sig['lead_lag_bias']), 4)
                    if p_sig.get('osint_bias') is not None:
                        cand['osint_bias'] = round(float(p_sig['osint_bias']), 4)
                        cand['osint_confidence'] = round(float(p_sig.get('osint_confidence') or 0.5), 4)
                        cand['osint_risk_veto'] = bool(p_sig.get('osint_risk_veto'))
                    # D1: Strictly gate LLM symbol dossier drift on config flag, explicit promotion
                    # (fresh_unpriced_catalyst, |conviction|>=0.45, uncertainty<=0.40), freshness/expires_at, and not veto.
                    _doss_c = dossiers_gpu_map.get(c_sym.upper()) if dossiers_enabled_gpu else None
                    _doss_eval = compute_llm_dossier_drift_adjustment(
                        _doss_c,
                        enabled=dossiers_enabled_gpu,
                        now_dt=now_dt_utc,
                    )
                    _doss_conv = float(_doss_eval['conviction'])
                    _doss_veto = bool(_doss_eval['risk_veto'])
                    _doss_mu = float(_doss_eval['mu_contrib'])
                    if _doss_c:
                        cand['dossier_conviction'] = round(_doss_conv, 4)
                        cand['dossier_risk_veto'] = _doss_veto
                    cand['dossier_drift_eligible'] = bool(_doss_eval['eligible'])
                    cand['dossier_drift_reason'] = str(_doss_eval['reason'])
                    _os_bias = float(p_sig.get('osint_bias') or 0.0)
                    _os_conf = max(0.35, min(1.0, float(p_sig.get('osint_confidence') or 0.5)))
                    _os_veto = bool(p_sig.get('osint_risk_veto'))
                    _ll_bias = float(p_sig.get('lead_lag_bias') or 0.0)
                    _osint_mu = max(-0.18, min(0.18, _os_bias * _os_conf * 0.22)) if (not _os_veto and abs(_os_bias) >= 0.15) else 0.0
                    _ll_mu = max(-0.08, min(0.08, _ll_bias * 0.10)) if abs(_ll_bias) >= 0.15 else 0.0
                    _know_mu = max(-0.30, min(0.30, _osint_mu + _doss_mu + _ll_mu + _regime_mu_prior))
                    if (_os_veto or _doss_veto) and _know_mu > 0.0:
                        _know_mu = 0.0
                    _ps_mu_contrib = 0.0
                    _ps_sig_c = pattern_opt_signals.get(c_sym.upper()) if pattern_opt_signals else None
                    if _ps_sig_c:
                        try:
                            from .pattern_shape_engine import compute_pattern_shape_option_overlay as _ps_opt_ov_c
                            _ps_ov = _ps_opt_ov_c(_ps_sig_c, c_type)
                            cand['pattern_shape_kind'] = _ps_ov['pattern_kind']
                            cand['pattern_shape_family'] = _ps_ov['pattern_family']
                            cand['pattern_shape_score'] = _ps_ov['pattern_score']
                            cand['pattern_shape_aligned'] = bool(_ps_ov['aligned'])
                            cand['pattern_shape_countertrend_override'] = bool(_ps_ov['allow_countertrend_override'])
                            if _ps_ov['aligned'] and not (_os_veto or _doss_veto):
                                _ps_mu_contrib = float(_ps_ov['mu_boost'])
                        except Exception:
                            _ps_mu_contrib = 0.0
                    cand['pattern_shape_mu_contrib'] = round(_ps_mu_contrib, 5)
                    _ora_mu_contrib = 0.0
                    _ora_meta_c = oracle_match_map.get(c_sym.upper()) if isinstance(oracle_match_map, dict) else None
                    if isinstance(_ora_meta_c, dict):
                        _oc_v = float(_ora_meta_c.get('oracle_conviction') or 0.0)
                        _os_v = str(_ora_meta_c.get('oracle_side') or 'long').lower()
                        cand['oracle_conviction'] = round(_oc_v, 4)
                        cand['oracle_side'] = _os_v
                        if _oc_v >= 2.5 and not (_os_veto or _doss_veto):
                            _ora_dir = 1.0 if _os_v in ('long', 'call', 'bull') else -1.0
                            _ora_mu_contrib = _ora_dir * min(0.12, max(0.0, (_oc_v - 2.2) * 0.08))
                    cand['oracle_mu_contrib'] = round(_ora_mu_contrib, 5)
                    mu_eff = max(-0.65, min(0.75, float(mu_eff) + _know_mu + _ps_mu_contrib + _ora_mu_contrib))
                    cand['osint_mu_contrib'] = round(_osint_mu, 5)
                    cand['dossier_mu_contrib'] = round(_doss_mu, 5)
                    cand['regime_mu_contrib'] = round(_regime_mu_prior, 5)
                    bl_info = bl_pq_map.get(str(cand.get('contract_id') or ''))
                    if isinstance(bl_info, dict):
                        cand.update(bl_info)
                    atm_b_c, atm_ss_c = compute_atm_delta_convexity_bonus(cand, cat_net=c_nlp)
                    cand['atm_delta_bonus'] = atm_b_c
                    cand['atm_delta_sweet_spot'] = atm_ss_c
                    if c_sym in ci_signals_map:
                        from .ci_foundation_engine import resolve_ci_directional_weight, resolve_ci_rank_weight
                        ci_s_g = ci_signals_map[c_sym]
                        w_ci_dir_g = resolve_ci_directional_weight(ci_s_g)
                        w_ci_rk_g = resolve_ci_rank_weight(ci_s_g)
                        cand['ci_directional_weight'] = round(w_ci_dir_g, 4)
                        cand['ci_rank_weight'] = round(w_ci_rk_g, 4)
                        cand['ci_rank_score'] = round(float(ci_s_g.get('ci_rank_score') or 0.0), 4)
                        cand['ci_cal_prob'] = round(float(ci_s_g.get('calibrated_continuation_prob') or ci_s_g.get('continuation_prob') or 0.50), 4)
                        cand['ci_brier_skill'] = round(float(ci_s_g.get('brier_skill') or 0.0), 5)
                        cand['ci_effective_weight'] = round(float(ci_s_g.get('effective_weight') or 0.0), 4)
                        if ci_s_g.get('ci_multi_horizon_coherence') is not None:
                            cand['ci_multi_horizon_coherence'] = round(float(ci_s_g['ci_multi_horizon_coherence']), 4)
                        if ci_s_g.get('ci_vol_q50_median') is not None:
                            cand['ci_vol_q50_median'] = round(float(ci_s_g['ci_vol_q50_median']), 4)
                        if ci_s_g.get('ci_short_dip_prob') is not None:
                            cand['ci_short_dip_prob'] = round(float(ci_s_g['ci_short_dip_prob']), 4)
                        if ci_s_g.get('ci_q30_short') is not None:
                            cand['ci_q30_short'] = round(float(ci_s_g['ci_q30_short']), 5)
                        # Allow Mamba-3 CI drift on BOTH new and held contracts (eliminating pre-trade vs held drift mismatch!)
                        if sniper_active and w_ci_dir_g > 0.0:
                            cont_g = float(cand['ci_cal_prob'])
                            mu_eff += max(-0.22, min(0.22, (cont_g - 0.50) * 0.45 * w_ci_dir_g))
                    if is_held_cand_gpu:
                        try:
                            from .option_sim_tracker import compute_posterior_option_drift
                            if h_anchor:
                                if h_anchor.get('fill_price') and float(h_anchor['fill_price']) > 0:
                                    held_anchor_fill_px = float(h_anchor['fill_price'])
                                drift_upd = compute_posterior_option_drift(
                                    anchor=h_anchor,
                                    current_spot=c_spot,
                                    current_iv=c_iv,
                                    live_prior_mu=mu_eff,
                                    option_type=c_type,
                                    dividend_yield=c_div_q,
                                    ex_dividend_date=c_div_meta.get('ex_dividend_date'),
                                    dividend_per_share=float(c_div_meta.get('dividend_per_share') or 0.0),
                                )
                                mu_eff = float(drift_upd['posterior_mu_eff'])
                                cand['sim_path_z_score'] = drift_upd['path_z_score']
                                cand['sim_directional_z'] = drift_upd['directional_z']
                        except Exception:
                            pass
                        if held_anchor_fill_px is None and h_meta_c.get('average_premium') and float(h_meta_c['average_premium']) > 0:
                            held_anchor_fill_px = float(h_meta_c['average_premium'])
                    # Model fair underlying vol using smooth surface-fitted IV when contract sits in a local IV pocket
                    base_vol_surface = (0.55 * fitted_iv + 0.45 * c_iv) if (0.05 <= fitted_iv <= 4.0 and abs(iv_resid) >= 0.01) else c_iv
                    c_opt_rv = cand.get('contract_realized_vol')
                    c_delta_abs = max(0.20, abs(float((cand.get('greeks') or {}).get('delta') or 0.45)))
                    if c_opt_rv is not None and float(c_opt_rv) > 0:
                        # De-lever option contract realized vol via |delta| * (spot / ask) elasticity clamp
                        elasticity = max(2.0, min(15.0, c_delta_abs * c_spot / max(true_ask, 0.25)))
                        implied_spot_rv = max(0.10, min(3.0, float(c_opt_rv) / elasticity))
                        base_vol_surface = 0.78 * base_vol_surface + 0.22 * implied_spot_rv
                    iv_eff=max(0.10, base_vol_surface * (1.0 + 0.06 * max(0.0, c_rb - 0.55)))
                    sig_j=max(0.03, min(0.14, iv_eff * 0.18))
                    opt_close_off_w = int(self.control.get('option_early_close_offset_minutes', 0) or 0)
                    dte_yrs = (
                        compute_intraday_dte_years(c_exp, now_dt_utc, option_close_offset_minutes=opt_close_off_w)
                        if c_exp
                        else max(1.0 / 365.0, c_dte / 365.0)
                    )
                    eff_bid_spec = true_bid if (0.0 < true_bid <= true_ask) else true_ask
                    if is_held_cand_gpu and held_anchor_fill_px and held_anchor_fill_px > 0.0:
                        sim_entry_px = held_anchor_fill_px
                    elif sniper_active and not is_held_cand_gpu and 0.0 < eff_bid_spec <= true_ask:
                        sim_entry_px = compute_stage1_maker_price(eff_bid_spec, true_ask, cand.get('min_ticks'))
                        cand['maker_entry_price'] = sim_entry_px
                    else:
                        sim_entry_px = true_ask
                    fair_ev_ref_px = (0.5 * (eff_bid_spec + true_ask)) if is_held_cand_gpu else sim_entry_px
                    if c_sym in ci_signals_map:
                        prev_ci_sp = float(cand.get('ci_ref_spot') or 0.0)
                        if (
                            prev_ci_sp <= 0.0
                            or abs(c_spot - prev_ci_sp) / max(c_spot, 0.01) > 0.0005
                            or cand.get('ci_signal_horizon') is None
                        ):
                            try:
                                _attach_ci_repricing(
                                    cand,
                                    c_sym,
                                    ci_signals_map[c_sym],
                                    spot_px=c_spot,
                                    entry_px=fair_ev_ref_px,
                                    dte_val=c_dte,
                                    iv_val=c_iv,
                                    q_div_val=c_div_q,
                                )
                            except Exception as exc_ci_re:
                                LOG.debug('options_worker pre-GPU CI re-anchor skipped for %s: %s', c_sym, exc_ci_re)
                    cand['sim_mu_eff'] = round(float(mu_eff), 5)
                    cand['sim_iv_eff'] = round(float(iv_eff), 5)
                    valid_cands.append((cand, c_sym, fair_ev_ref_px, sim_entry_px, c_dte, eff_c_nlp, iv_resid))
                    cos_info = cos_smile_map.get(str(cand.get('contract_id') or ''))
                    if isinstance(cos_info, dict):
                        if cos_info.get('cos_fair_price') is not None:
                            cand['cos_fair_price'] = round(float(cos_info['cos_fair_price']), 4)
                        if cos_info.get('cos_smile_edge_usd') is not None:
                            cand['cos_smile_edge_usd'] = round(float(cos_info['cos_smile_edge_usd']), 2)
                    _rv_h_spec = p_sig.get('rough_vol_hurst') if p_sig.get('rough_vol_hurst') is not None else p_sig.get('rough_hurst_h')
                    _skew_spec = cand.get('skew_slope')
                    batch_specs.append({
                        'symbol': c_sym,
                        'contract_id': str(cand.get('contract_id') or ''),
                        'spot': c_spot,
                        'strike': c_strike,
                        'ask': true_ask,
                        'bid': eff_bid_spec,
                        'entry_price': sim_entry_px,
                        'is_held': bool(is_held_cand_gpu),
                        'mark_mid': round(0.5 * (eff_bid_spec + true_ask), 4),
                        'dividend_yield': c_div_q,
                        'iv': c_iv,
                        'iv_eff': iv_eff,
                        'dte_years': dte_yrs,
                        'expiration': str(c_exp or ''),
                        'option_type': c_type,
                        'mu_eff': mu_eff,
                        'lambda_eff': lambda_eff,
                        'mu_j_eff': mu_j_eff,
                        'sigma_j': sig_j,
                        **({'rough_vol_hurst': float(_rv_h_spec)} if _rv_h_spec is not None else {}),
                        **({'skew_slope': float(_skew_spec)} if _skew_spec is not None else {}),
                    })

            if batch_specs:
                sim_tp_pct = 0.35 if sniper_active else 0.30
                # Unified stop-loss synced with live protection cap (`option_live_max_stop_loss_pct`, default 25%, up to 45% swing)
                sim_sl_pct = max(0.12, min(0.45, float(self.control.get('option_live_max_stop_loss_pct', 25.0)) / 100.0))
                batched_out = []
                with cuda_gpu_burst_lock(self.root, timeout=90.0, caller='options_pricer') as gpu_lock_acq:
                    pricer_on_cuda = str(getattr(pricer, 'device', '')).lower().startswith('cuda')
                    if not gpu_lock_acq and pricer_on_cuda:
                        errors['gpu_lock_deferred'] = 'cuda_gpu_burst_lock timeout; deferred GPU pricing to prevent WDDM deadlock'
                    else:
                        try:
                            batched_out = pricer.price_contracts_batched(
                                batch_specs,
                                paths=131_072,
                                steps=64,
                                risk_free_rate=0.045,
                                tp_pct=sim_tp_pct,
                                sl_pct=sim_sl_pct,
                            )
                        except Exception as exc_p:
                            batched_out = pricer.price_contracts_batched(
                                batch_specs,
                                paths=16_384,
                                steps=32,
                                risk_free_rate=0.045,
                                tp_pct=sim_tp_pct,
                                sl_pct=sim_sl_pct,
                            )
                        try:
                            import torch as _t_vram  # type: ignore
                            if isinstance(getattr(_t_vram, '__version__', None), str) and _t_vram.cuda.is_available():
                                cuda_vram_allocated_mb = round(float(_t_vram.cuda.memory_allocated() / (1024.0 * 1024.0)), 2)
                                cuda_vram_reserved_mb = round(float(_t_vram.cuda.memory_reserved() / (1024.0 * 1024.0)), 2)
                        except Exception:
                            pass
                gpu_priced_ts = utcnow()
                cb_tripped = bool(rguard.check_circuit_breakers()[0]) or bool(getattr(rguard, 'is_halted', False)) or bool(ledger_halted)
                for (cand, c_sym, c_ask, c_sim_entry, c_dte, c_nlp, iv_resid), b_spec, b_res in zip(valid_cands, batch_specs, batched_out):
                    cand['gpu_priced_at']=gpu_priced_ts
                    cand['gpu_ref_spot']=round(float(b_spec['spot']), 4)
                    cand['gpu_ref_bid']=round(float(b_spec['bid']), 4)
                    cand['gpu_ref_ask']=round(float(b_spec['ask']), 4)
                    cand['gpu_ref_maker_px']=round(float(b_spec['entry_price']), 4)
                    cand['gpu_ref_iv']=round(float(b_spec['iv']), 6)
                    b_spot_v = float(b_spec['spot'])
                    b_strike_v = float(b_spec['strike'])
                    b_is_call = str(b_spec.get('option_type') or cand.get('type') or cand.get('option_type') or 'call').lower().startswith('c')
                    intrinsic_gpu = max(0.0, b_spot_v - b_strike_v) if b_is_call else max(0.0, b_strike_v - b_spot_v)
                    blended_gpu_px=round(max(intrinsic_gpu, 0.65 * float(b_res['mc_price']) + 0.35 * float(b_res['lsm_price'])), 4)
                    cand['gpu_rn_mc_price']=blended_gpu_px
                    is_held_out = bool(cand.get('contract_id') in held_opt_cids)
                    if is_held_out:
                        h_mu_c = float(cand.get('sim_mu_eff') or 0.045)
                        h_q_c = float(cand.get('dividend_yield') or 0.0)
                        h_rn_c = 0.045 - h_q_c
                        h_typ_c = str(cand.get('type') or cand.get('option_type') or 'call').lower()
                        h_dir_c = 1.0 if h_typ_c.startswith('c') else -1.0
                        if h_dir_c * (h_mu_c - h_rn_c) < 0.0:
                            h_del_c = abs(float((cand.get('greeks') or {}).get('delta') or 0.45)) * h_dir_c
                            h_sp_c = float(cand.get('spot') or cand.get('strike') or 50.0)
                            h_tau_c = min(max(1.0 / 365.0, float(c_dte or 14.0) / 365.0), 5.0 / 252.0)
                            h_adj_c = 0.25 * (h_mu_c - h_rn_c) * h_sp_c * h_del_c * h_tau_c
                            blended_gpu_px = round(max(0.01, intrinsic_gpu, blended_gpu_px + max(-0.25 * blended_gpu_px, min(0.0, h_adj_c))), 4)
                    cand['gpu_mc_price']=blended_gpu_px
                    cand['gpu_lsm_price']=round(max(intrinsic_gpu, float(b_res['lsm_price'])), 4)
                    cand['gpu_early_exercise_premium']=round(float(b_res['early_exercise_premium'] or 0.0), 4)
                    fp_tp_pop=float(b_res.get('first_passage_tp_pop') or 0.0)
                    cand['gpu_first_passage_tp_pop']=round(fp_tp_pop, 4)
                    losing_sl_val = (
                        float(b_res['losing_stop_rate'])
                        if b_res.get('losing_stop_rate') is not None
                        else float(b_res.get('stop_out_prob') or 0.0)
                    )
                    cand['gpu_stop_out_prob']=round(losing_sl_val, 4)
                    cand['gpu_losing_stop_rate']=round(losing_sl_val, 4)
                    if b_res.get('stop_triggered_rate') is not None:
                        cand['gpu_stop_triggered_rate']=round(float(b_res['stop_triggered_rate']), 4)
                    if b_res.get('trail_armed_rate') is not None:
                        cand['gpu_trail_armed_rate']=round(float(b_res['trail_armed_rate']), 4)
                    cand['gpu_optimal_tp_pct']=round(float(b_res.get('optimal_tp_pct') or 30.0), 1)
                    raw_pw_ev=float(b_res.get('pathwise_ev_dollars') or 0.0)
                    if is_held_out:
                        cand['gpu_total_trade_ev']=round(raw_pw_ev, 2)
                        cand['gpu_pathwise_ev']=round(raw_pw_ev + (float(c_sim_entry) - float(c_ask)) * 100.0, 2)
                    else:
                        cand['gpu_pathwise_ev']=round(raw_pw_ev, 2)
                    cand['vanna']=b_res.get('vanna', 0.0)
                    cand['charm']=b_res.get('charm', 0.0)
                    cand['vomma']=b_res.get('vomma') or 0.0
                    # Pure physical-measure POP (strictly executed net return profitability); store Q-measure POP separately
                    rn_pop_val=float(b_res.get('rn_mc_pop') if b_res.get('rn_mc_pop') is not None else b_res.get('mc_pop', 0.0))
                    cand['gpu_rn_pop']=round(rn_pop_val, 4)
                    if b_res.get('phys_pop') is not None:
                        phys_pop_val=float(b_res['phys_pop'])
                        cand['gpu_phys_pop']=round(phys_pop_val, 4)
                    elif fp_tp_pop > 0.0:
                        phys_pop_val=fp_tp_pop
                    else:
                        phys_pop_val=float(b_res.get('mc_pop') or 0.0)
                    cand['gpu_mc_pop']=round(phys_pop_val, 4)
                    mc_fair_ev=(blended_gpu_px - c_ask) * 100.0
                    cand['sim_mc_fair_ev']=round(mc_fair_ev, 2)
                    pw_ev_val=float(cand['gpu_pathwise_ev'])
                    # Pure GPU EV blend without deprecated 35% historical_replay_mean_pnl contamination
                    cand['gpu_mc_ev']=round(0.55 * pw_ev_val + 0.45 * mc_fair_ev, 2)
                    if bool(self.control.get('snell_stopping_enabled', True)):
                        if b_res.get('gpu_snell_ev') is not None:
                            cand['gpu_snell_ev'] = round(float(b_res['gpu_snell_ev']), 2)
                        if b_res.get('gpu_snell_opt_stop_prob') is not None:
                            cand['gpu_snell_opt_stop_prob'] = round(float(b_res['gpu_snell_opt_stop_prob']), 4)
                        if isinstance(b_res.get('gpu_snell_surface'), dict):
                            cand['gpu_snell_surface'] = b_res['gpu_snell_surface']
                    # Preserve full-chain surface_pool COS fit from L3454-3457; only backfill from batch if absent
                    if cand.get('cos_fair_price') is None and b_res.get('cos_fair_price') is not None:
                        cand['cos_fair_price'] = round(float(b_res['cos_fair_price']), 4)
                    if cand.get('cos_smile_edge_usd') is None and b_res.get('cos_smile_edge_usd') is not None:
                        cand['cos_smile_edge_usd'] = round(float(b_res['cos_smile_edge_usd']), 2)
                    if b_res.get('symbol_rho') is not None:
                        cand['symbol_rho'] = round(float(b_res['symbol_rho']), 4)
                    # R9: Preserve explicit unit-named CVaR fields (USD per contract + outlay fraction, ZERO magnitude heuristics)
                    outlay_usd_w = max(1e-6, float(b_spec.get('entry_price') or c_sim_entry or c_ask or 0.01) * 100.0)
                    mc_cvar_usd_w = round(abs(float(b_res.get('cvar_99_usd') if b_res.get('cvar_99_usd') is not None else b_res['cvar_99'])), 2)
                    mc_cvar_frac_w = (
                        round(min(1.0, max(0.0, float(b_res['cvar_99_outlay_frac']))), 6)
                        if b_res.get('cvar_99_outlay_frac') is not None
                        else round(min(1.0, max(0.0, mc_cvar_usd_w / outlay_usd_w)), 6)
                    )
                    cand['gpu_mc_cvar99']=round(float(b_res['cvar_99']), 2)
                    cand['gpu_mc_cvar99_usd']=mc_cvar_usd_w
                    cand['gpu_mc_cvar99_outlay_frac']=mc_cvar_frac_w
                    raw_sc_w = (
                        b_res.get('pathwise_cvar99_usd')
                        if b_res.get('pathwise_cvar99_usd') is not None
                        else b_res.get('stopped_cvar_99')
                    )
                    if raw_sc_w is not None:
                        sc_usd_w = round(abs(float(raw_sc_w)), 2)
                        sc_frac_w = (
                            round(min(1.0, max(0.0, float(b_res['pathwise_cvar99_outlay_frac']))), 6)
                            if b_res.get('pathwise_cvar99_outlay_frac') is not None
                            else round(min(1.0, max(0.0, sc_usd_w / outlay_usd_w)), 6)
                        )
                        cand['gpu_stopped_cvar99']=round(float(b_res.get('stopped_cvar_99') if b_res.get('stopped_cvar_99') is not None else sc_usd_w), 2)
                        cand['pathwise_cvar99']=sc_usd_w
                        cand['pathwise_cvar99_usd']=sc_usd_w
                        cand['pathwise_cvar99_outlay_frac']=sc_frac_w
                        cand['gpu_stopped_cvar99_usd']=sc_usd_w
                        cand['gpu_stopped_cvar99_outlay_frac']=sc_frac_w
                    cand['cvar_unit']=str(b_res.get('cvar_unit') or 'usd_per_contract')
                    cand['cvar_outlay_usd']=round(outlay_usd_w, 2)
                    cand['gpu_device']=b_res['device']
                    if hasattr(rguard, 'compute_quarter_kelly'):
                        qk_info = rguard.compute_quarter_kelly(
                            pop=float(cand['gpu_mc_pop']),
                            ask_price=c_ask,
                            expected_ev_dollars=float(cand['gpu_mc_ev']),
                            sl_pct=sim_sl_pct,
                        )
                        cand['risk_guard_kelly_f'] = qk_info.get('kelly_f', 0.0)
                        cand['risk_guard_kelly_usd'] = qk_info.get('allocated_usd', 0.0)
                    cand['risk_guard_kelly_corridor']=bool(corridor_floor<=float(cand.get('effective_min_outlay') or cand.get('long_maximum_loss_before_fees') or 0)<=corridor_cap and not cb_tripped)
                    # Binary Earnings IV-Crush Shield (DS-6 enriched): attach expected_iv_crush_pct & tighten on severe crush (>= 30%)
                    iv_crush_veto = _apply_earnings_iv_crush_veto(cand, c_sym, c_dte, c_nlp)
                    _elig_gpu = _eval_eligibility(cand, c_sym)
                    cand['execution_eligible'] = False if (cb_tripped or iv_crush_veto or cand.get('held_only_monitor')) else _elig_gpu
                    if not cand['execution_eligible']:
                        cand['sniper_qualified'] = False
                    if cand.get('contract_id'):
                        pending_gpu_writes.append((cand['contract_id'], cand, utcnow()))
                        if cand['contract_id'] in held_opt_cids:
                            written_held_cids.add(cand['contract_id'])
                    gpu_enriched+=1
        except Exception as exc:
            errors['gpu_pricer_enrichment']=type(exc).__name__+': '+str(exc)[:120]
        phase_timings_ms['gpu_pricer_ms'] = round((time.perf_counter() - t_gpu_start) * 1000.0, 2)
        # Global Halt / Circuit-Breaker / IV-Crush Coherence Sweep across ALL candidates (including cached & non-GPU-batch rows)
        try:
            post_halt_state = self.ledger.get('halt') if hasattr(self.ledger, 'get') else None
            post_rm_state = (self.ledger.get('risk_marks') or {}) if hasattr(self.ledger, 'get') else {}
            post_day_pnl = float(post_rm_state.get('day_pnl') or 0.0) if isinstance(post_rm_state, dict) else live_day_pnl
            post_loss_anchor = (float(post_rm_state.get('day_start') or 0.0) if isinstance(post_rm_state, dict) else 0.0) or eq
            post_daily_loss_limit = -(post_loss_anchor * daily_loss_frac) if post_loss_anchor > 0.0 else dyn_daily_loss_limit
            effective_cb_tripped = bool(
                cb_tripped
                or ledger_halted
                or post_halt_state
                or (post_loss_anchor > 0.0 and post_day_pnl <= post_daily_loss_limit)
            )
        except Exception:
            effective_cb_tripped = bool(cb_tripped or ledger_halted)
        for r_coh in all_candidates:
            if not isinstance(r_coh, dict):
                continue
            sym_coh = str(r_coh.get('symbol') or '')
            if 'earnings_iv_crush_veto' not in r_coh:
                dte_coh = float(r_coh.get('dte_days') if r_coh.get('dte_days') is not None else 14.0)
                _apply_earnings_iv_crush_veto(r_coh, sym_coh, dte_coh, float(cat_net_map.get(sym_coh, 0.0)))
            if (
                effective_cb_tripped
                or r_coh.get('earnings_iv_crush_veto')
                or r_coh.get('held_only_monitor')
                or r_coh.get('cooldown_or_veto_blocked')
            ):
                r_coh['execution_eligible'] = False
                r_coh['sniper_qualified'] = False
                if effective_cb_tripped:
                    r_coh['risk_guard_kelly_corridor'] = False
        for r_fb in reports:
            fb_cid = r_fb.get('contract_id')
            if fb_cid and fb_cid in held_opt_cids and fb_cid in prev_gpu_map and fb_cid not in written_held_cids:
                pending_gpu_writes.append((fb_cid, r_fb, r_fb.get('observed_at') or utcnow()))
                written_held_cids.add(fb_cid)
        t_db_g0 = time.perf_counter()
        if pending_gpu_writes:
            try:
                if hasattr(self.store, 'research_batch'):
                    self.store.research_batch('option_research', pending_gpu_writes)
                else:
                    for g_cid, g_res, g_ts in pending_gpu_writes:
                        self.store.research('option_research', g_cid, g_res, updated_at=g_ts)
            except Exception as exc_w:
                errors['gpu_batch_write'] = type(exc_w).__name__ + ': ' + str(exc_w)[:120]
        db_write_ms_accum += (time.perf_counter() - t_db_g0) * 1000.0
        phase_timings_ms['db_write_ms'] = round(db_write_ms_accum, 2)
        phase_timings_ms['total_ms'] = round((time.perf_counter() - t_cycle_start) * 1000.0, 2)
        LOG.info(
            'options_worker cycle_ms=%.1f phases=%s vram_alloc_mb=%.2f vram_res_mb=%.2f eval=%d qual=%d gpu=%d',
            phase_timings_ms['total_ms'],
            json.dumps(phase_timings_ms, separators=(',', ':')),
            cuda_vram_allocated_mb,
            cuda_vram_reserved_mb,
            evaluated,
            qualified,
            gpu_enriched,
        )
        def _ci_rank_sort_bonus(r_obj):
            rw_s = float(r_obj.get('ci_rank_weight') or 0.0)
            rk_s = float(r_obj.get('ci_rank_score') or 0.0)
            ci_part = 0.0
            if rw_s > 0.0 and abs(rk_s) >= 1e-6:
                dir_s = 1.0 if str(r_obj.get('type') or r_obj.get('option_type') or 'call').lower().startswith('c') else -1.0
                ci_part = max(-0.08, min(0.12, 0.08 * rw_s * (rk_s * dir_s)))
            # Empirical ATM Delta 0.38-0.56 Gamma-Convexity Sweet-Spot bonus + BL P/Q structural edge tilt
            atm_b, atm_ss = compute_atm_delta_convexity_bonus(r_obj, cat_net=float(cat_net_map.get(str(r_obj.get('symbol') or ''), 0.0)))
            r_obj['atm_delta_bonus'] = atm_b
            r_obj['atm_delta_sweet_spot'] = atm_ss
            bl_part = max(-0.025, min(0.035, 0.035 * float(r_obj.get('bl_pq_edge_ratio') or 0.0)))
            vega_part = max(-0.015, min(0.020, 0.05 * float(r_obj.get('ci_vega_edge') or 0.0)))
            return round(ci_part + atm_b + bl_part + vega_part, 4)

        fresh_gpu_cids = {str(g_cid) for g_cid, _, _ in pending_gpu_writes if g_cid}
        now_sort_utc = datetime.now(timezone.utc)

        def _is_fresh_sota_gpu(r_obj) -> bool:
            if r_obj.get('gpu_snell_ev') is None:
                return False
            cid_r = str(r_obj.get('contract_id') or '')
            if cid_r and cid_r in fresh_gpu_cids:
                return True
            ts_r = r_obj.get('gpu_priced_at')
            if not ts_r:
                return False
            try:
                age_r = (now_sort_utc - parse_timestamp(str(ts_r))).total_seconds()
                max_a = rth_gpu_max_age if is_session_open else 7200.0
                return 0.0 <= age_r <= max_a
            except Exception:
                return False

        all_candidates.sort(key=lambda r:(
            not r.get('cooldown_or_veto_blocked', False),
            r.get('execution_eligible',False),
            _is_fresh_sota_gpu(r),
            r.get('gpu_snell_ev') is not None,
            r.get('gpu_mc_ev') is not None,
            r.get('is_sweet_spot_manifold', False),
            r.get('symbol') in active_scan_set,
            corridor_floor <= float(r.get('effective_min_outlay') or r.get('long_maximum_loss_before_fees') or 0) <= corridor_cap,
            round((float(r['calibrated_expected_return']) if r.get('calibrated_expected_return') is not None else -9.99) - float(r.get('option_exhaustion_penalty') or 0.0) + _ci_rank_sort_bonus(r), 4) if sniper_active else 0.0,
            round(float(r.get('gpu_mc_pop') or 0.0) if sniper_active else max(float(r.get('gpu_mc_pop') or 0.0), float(r.get('historical_replay_profit_fraction') or 0.0)) + max(-0.02, min(0.025, -float(r.get('iv_surface_residual') or 0.0) * 0.40)), 4),
            round(float(r.get('gpu_snell_ev') if r.get('gpu_snell_ev') is not None else (r.get('gpu_pathwise_ev') or 0.0)), 2) if sniper_active else ((r.get('historical_replay_mean_pnl') or 0) >= 5.0),
            not r.get('is_short_lived',False),
            r.get('historical_replay_mean_pnl') or -1e100
        ),reverse=True)
        top_candidates = list(all_candidates[:30])
        top_cids = {c.get('contract_id') for c in top_candidates if c.get('contract_id')}
        # Preserve top dynamic-discovery contracts inside published top_candidates when pushed beyond slot 30
        if dyn_syms_set and len(all_candidates) > 30:
            dyn_in_top = sum(1 for c in top_candidates if c.get('discovery_source') == 'dynamic_discovery')
            if dyn_in_top < min(6, len(dyn_syms_set) * 2):
                dyn_tail = [
                    c for c in all_candidates[30:]
                    if c.get('discovery_source') == 'dynamic_discovery'
                    and not c.get('cooldown_or_veto_blocked', False)
                    and c.get('contract_id') not in top_cids
                ][:max(0, min(6, len(dyn_syms_set) * 2) - dyn_in_top)]
                if dyn_tail:
                    keep_n = max(0, 30 - len(dyn_tail))
                    top_candidates = top_candidates[:keep_n] + dyn_tail
                    top_cids = {c.get('contract_id') for c in top_candidates if c.get('contract_id')}
        # In NEUTRAL_ROTATION / intraday_bull_reversal / holiday sessions, ensure both Calls and Puts
        # stay represented in option_discovery when both sides have active unblocked contracts
        need_dir_balance = bool((not is_bear_scan and not is_bull_scan) or is_bull_rev_scan or is_holiday_week_scan)
        if need_dir_balance and len(all_candidates) > 30:
            for req_kind in ('call', 'put'):
                has_kind_top = any(
                    str(c.get('type') or '').lower() == req_kind and not c.get('cooldown_or_veto_blocked', False)
                    for c in top_candidates
                )
                if not has_kind_top:
                    tail_kind = [
                        c for c in all_candidates[30:]
                        if str(c.get('type') or '').lower() == req_kind
                        and not c.get('cooldown_or_veto_blocked', False)
                        and c.get('contract_id') not in top_cids
                    ][:4]
                    if tail_kind:
                        # Replace lowest-ranked non-dynamic tail items to keep both sides represented
                        replaced = 0
                        for idx_rep in range(len(top_candidates) - 1, -1, -1):
                            if replaced >= len(tail_kind):
                                break
                            if top_candidates[idx_rep].get('discovery_source') != 'dynamic_discovery':
                                top_candidates[idx_rep] = tail_kind[replaced]
                                replaced += 1
                        top_cids = {c.get('contract_id') for c in top_candidates if c.get('contract_id')}
        try:
            today_str = datetime.now(_NY_TZ).date().isoformat()
            with self.store.transaction() as c_prune:
                c_prune.execute("DELETE FROM option_research WHERE COALESCE(json_extract(payload, '$.expiration'), '') != '' AND json_extract(payload, '$.expiration') < ?", (today_str,))
        except Exception:
            pass
        # Build/refresh DS-1 opening-gap playbook BEFORE finalizing option_discovery[:30] so all non-held
        # playbook contracts are guaranteed representation inside service.py's scan pool (P0-3 fix).
        playbook_status = {'status': 'skipped_session_open'}
        if not is_session_open:
            t_pb0 = time.perf_counter()
            try:
                pb_seen_cids = set()
                pb_pool = []
                for src_list in (cands_for_gpu, top_candidates, all_candidates[:64]):
                    for item_pb in (src_list or ()):
                        if not isinstance(item_pb, dict):
                            continue
                        cid_pb = str(item_pb.get('contract_id') or '')
                        if cid_pb and cid_pb not in pb_seen_cids:
                            pb_seen_cids.add(cid_pb)
                            pb_pool.append(item_pb)
                _osint_pb_map = {
                    str(k_os).strip().upper(): {
                        'osint_bias': v_os.get('osint_bias'),
                        'osint_confidence': v_os.get('osint_confidence'),
                        'osint_risk_veto': bool(v_os.get('osint_risk_veto')),
                    }
                    for k_os, v_os in (physics_map or {}).items()
                    if isinstance(v_os, dict) and (v_os.get('osint_bias') is not None or v_os.get('osint_risk_veto'))
                }
                _tilt_pb = (self.ledger.get('behavioral_tilt_state') or {}) if hasattr(self.ledger, 'get') else {}
                playbook_status = self._maybe_build_opening_gap_playbook(
                    is_session_open=is_session_open,
                    candidates=pb_pool,
                    held_opt_cids=held_opt_cids,
                    ci_signals_map=ci_signals_map,
                    sniper_active=sniper_active,
                    macro_regime=macro_reg_w,
                    behavioral_tilt_state=_tilt_pb,
                    osint_map=_osint_pb_map,
                )
            except Exception as exc_pb:
                LOG.warning('options_worker off-hours gap playbook failed: %s', exc_pb)
                playbook_status = {'status': 'error', 'error': f'{type(exc_pb).__name__}: {str(exc_pb)[:120]}'}
                errors['opening_gap_playbook'] = playbook_status['error']
            phase_timings_ms['gap_playbook_ms'] = round((time.perf_counter() - t_pb0) * 1000.0, 2)
        try:
            active_pb = self.ledger.get('opening_gap_playbook') if hasattr(self.ledger, 'get') else None
            pb_cmap = (active_pb.get('contracts') or {}) if isinstance(active_pb, dict) else {}
            if isinstance(pb_cmap, dict) and pb_cmap:
                non_held_pb_cids = [
                    str(k) for k, v in sorted(
                        pb_cmap.items(),
                        key=lambda kv: float((kv[1] or {}).get('expected_open_snell_ev') or -1e9),
                        reverse=True,
                    )
                    if isinstance(v, dict) and not bool(v.get('is_held')) and str(k) not in held_opt_cids
                ]
                by_cid_all = {str(c.get('contract_id') or ''): c for c in all_candidates if isinstance(c, dict) and c.get('contract_id')}
                missing_pb = [by_cid_all[cid_p] for cid_p in non_held_pb_cids if cid_p in by_cid_all and cid_p not in top_cids]
                if missing_pb:
                    pb_set = set(non_held_pb_cids)
                    for m_cand in missing_pb:
                        if len(top_candidates) < 30:
                            top_candidates.append(m_cand)
                            top_cids.add(str(m_cand.get('contract_id') or ''))
                        else:
                            # Replace lowest-ranked non-playbook, non-eligible slot
                            for idx_rep in range(len(top_candidates) - 1, -1, -1):
                                cur_c = top_candidates[idx_rep]
                                cur_cid = str(cur_c.get('contract_id') or '')
                                if cur_cid not in pb_set and not cur_c.get('execution_eligible', False):
                                    top_candidates[idx_rep] = m_cand
                                    top_cids.discard(cur_cid)
                                    top_cids.add(str(m_cand.get('contract_id') or ''))
                                    break
        except Exception:
            pass
        has_eligible = (not effective_cb_tripped) and any(
            r.get('execution_eligible') and not r.get('cooldown_or_veto_blocked', False) for r in top_candidates
        )
        self.ledger.set('option_discovery',{
            'observed_at':utcnow(),
            'candidates':top_candidates,
            'execution_eligible':has_eligible,
            'gpu_enriched_candidates':gpu_enriched,
            'dynamic_discovery_symbols':list(dyn_syms),
        })
        return self.health(status='partial' if errors else 'healthy',selected_underlyings=selected,
            dynamic_discovery_symbols=list(dyn_syms),
            contracts_evaluated=evaluated,liquidity_qualified=qualified,gpu_enriched=gpu_enriched,rejections=rejected,errors=errors,
            opening_gap_playbook=playbook_status,
            phase_timings_ms=phase_timings_ms,cuda_vram_allocated_mb=cuda_vram_allocated_mb,cuda_vram_reserved_mb=cuda_vram_reserved_mb,
            source='Observed RH chains, quotes, Greeks, GPUOptionsPricer CUDA SDE & RiskGuard',live_orders_placed=0)


