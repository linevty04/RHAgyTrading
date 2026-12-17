"""
Comprehensive Offline Verification Suite for:
1. 3 Live Dynamic Discovery Option Slots (beyond the 36 hardcoded core symbols)
2. Intraday Option-Exhaustion Guard & Soft Ranking Penalty
3. Crypto-Miner Cluster Normalization & Dynamic-Symbol Safety in PortfolioGreekEngine

Account YOUR_RH_ACCOUNT_ID ONLY. 100% offline/mocked, zero broker writes, zero warnings under `python -W always`.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import types as _types
import unittest
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
import zoneinfo

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "Options_Trading_Campaign") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "Options_Trading_Campaign"))

from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.options_worker import (
    OptionsWorker,
    compute_option_exhaustion_penalty,
    eval_option_eligibility,
    evaluate_contract,
    select_dynamic_discovery_option_symbols,
)
from trading_control.portfolio_greeks import (
    CRYPTO_MINERS_BETA_CLUSTER,
    CRYPTO_MINERS_BETA_SYMBOLS,
    DEFAULT_DYNAMIC_SYMBOL_BETA,
    DEFAULT_SYMBOL_CLUSTER_MAP,
    PortfolioGreekEngine,
    resolve_symbol_beta,
    resolve_symbol_cluster,
)
from trading_control.types import OrderIntent, utcnow

_NY_TZ = zoneinfo.ZoneInfo("America/New_York")


@contextmanager
def _override_sys_modules(**overrides):
    sentinel = object()
    saved = {k: sys.modules.get(k, sentinel) for k in overrides}
    sys.modules.update(overrides)
    try:
        yield
    finally:
        for k, prev in saved.items():
            if prev is sentinel:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _init_temp_workspace(root: Path, *, extra_control: dict | None = None, extra_disc: dict | None = None) -> tuple[Ledger, DiscoveryStore]:
    (root / "database").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    cfg = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "mode": "live",
        "options_trading_enabled": True,
        "options_centric_mode": True,
        "sniper_options_calibration": True,
        "force_sniper_in_tests": True,
        "dynamic_discovery_option_slots": 3,
        "intraday_option_exhaustion_max_chg_pct": 0.45,
        "intraday_option_exhaustion_early_max_chg_pct": 0.55,
        "sniper_gpu_batch_cap": 12,
        "sniper_maker_max_spread_pct": 0.060,
        "sniper_catalyst_max_spread_pct": 0.065,
        "sniper_two_tick_max_spread_pct": 0.075,
        "sniper_min_abs_delta": 0.30,
        "sniper_max_abs_delta": 0.68,
        "sniper_min_pop": 0.440,
        "sniper_min_pathwise_ev_usd": 0.50,
        "sniper_min_calibrated_ev_usd": 3.00,
        "sniper_min_calibrated_ev_outlay_frac": 0.010,
        "sniper_countertrend_r1_block": 0.015,
        "cash_floor_usd": 1000.0,
        "cash_floor_nav_fraction": 0.30,
        "active_options_pool_nav_fraction": 0.70,
        "option_risk_base_fraction": 0.08,
        "option_risk_max_fraction": 0.12,
        "option_risk_fraction": 0.08,
        "max_daily_theta_burn_fraction": 0.0045,
        "max_cluster_fraction": 0.28,
        "tenor_min_dte": 7,
        "tenor_max_dte": 35,
        "tenor_prohibited_dte": 4,
        "delta_corridor_aligned_multiplier": 1.35,
        "delta_corridor_neutral_multiplier": 0.65,
        "options_core_universe": ["XLF", "SLV", "MARA", "IREN", "WULF", "IONQ", "INTC", "ASTS"],
        "symbols": ["SPY", "QQQ"],
        "themes": {
            "XLF": "traditional_banking",
            "SLV": "precious_metals",
            "MARA": "crypto_digital_assets",
            "IREN": "ai_infrastructure",
            "WULF": "ai_infrastructure",
            "IONQ": "quantum_computing",
            "INTC": "ai_semiconductors",
            "ASTS": "aerospace_defense",
            "APLD": "ai_infrastructure",
        },
    }
    if extra_control:
        cfg.update(extra_control)
    (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    disc_cfg = {
        "max_ranked_symbols": 50,
        "option_batch_underlyings": 2,
        "option_contracts_per_underlying": 8,
        "option_min_dte": 7,
        "option_max_dte": 35,
        "option_min_open_interest": 200,
        "option_max_spread_fraction": 0.06,
        "option_quote_max_age_seconds": 300,
        "option_chain_cache_ttl_seconds": 2700,
        "options_gpu_memory_fraction": 0.25,
    }
    if extra_disc:
        disc_cfg.update(extra_disc)
    (root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")
    return Ledger(root / "database" / "control.db"), DiscoveryStore(root / "database" / "discovery.db")


class TestAbtpDiscoveryAndExhaustion(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Dynamic Discovery Option Slots (Helper + End-to-End OptionsWorker)
    # ------------------------------------------------------------------

    def test_01_select_dynamic_discovery_filters_traps_and_picks_exact_3_non_core(self) -> None:
        core_36 = ["XLF", "XLE", "TLT", "SLV", "IBIT", "MARA", "IREN", "WULF", "INTC", "IONQ", "ASTS", "APLD"]
        candidates = [
            # Core symbols MUST be excluded
            {"symbol": "MARA", "name": "MARA Holdings", "discovery_score": 99.0, "sources": ["unusual_options", "intraday_momentum_options"], "scanner": {"Last": 12.0, "% Change": 0.08, "Relative volume": 5.0, "Market cap": 5e9}},
            {"symbol": "IREN", "name": "Iris Energy", "discovery_score": 98.0, "sources": ["unusual_options", "negative_movers"], "scanner": {"Last": 15.0, "% Change": -0.09, "Relative volume": 4.5, "Market cap": 4e9}},
            # Crypto tickers/pairs MUST be excluded
            {"symbol": "BTC-USD", "name": "Bitcoin", "discovery_score": 97.0, "sources": ["unusual_options"], "scanner": {"Last": 92000.0, "% Change": 0.06, "Relative volume": 4.0, "Market cap": 1e12}},
            {"symbol": "ETH", "name": "Ethereum", "discovery_score": 96.0, "sources": ["unusual_options"], "scanner": {"Last": 3200.0, "% Change": 0.05, "Relative volume": 4.0, "Market cap": 3e11}},
            {"symbol": "SOL", "name": "Solana", "discovery_score": 95.0, "sources": ["unusual_options"], "scanner": {"Last": 210.0, "% Change": 0.08, "Relative volume": 4.0, "Market cap": 9e10}},
            # Leveraged / inverse / derivative ETFs MUST be excluded
            {"symbol": "TQQQ", "name": "ProShares UltraPro QQQ", "discovery_score": 95.0, "sources": ["unusual_options"], "scanner": {"Last": 80.0, "% Change": 0.06, "Relative volume": 4.0, "Market cap": 2e10}},
            {"symbol": "NVDL", "name": "GraniteShares 2x Long NVDA Daily ETF", "discovery_score": 94.0, "sources": ["unusual_options"], "scanner": {"Last": 65.0, "% Change": 0.09, "Relative volume": 5.0, "Market cap": 5e9}},
            {"symbol": "BITX", "name": "2x Bitcoin Strategy ETF", "discovery_score": 93.0, "sources": ["unusual_options"], "scanner": {"Last": 55.0, "% Change": 0.07, "Relative volume": 3.0, "Market cap": 2e9}},
            {"symbol": "XLEV", "name": "Direxion Daily 2x Bull Tech ETF", "discovery_score": 92.0, "sources": ["unusual_options"], "scanner": {"Last": 42.0, "% Change": 0.07, "Relative volume": 3.0, "Market cap": 1e9}},
            # Penny traps (< $5.00) MUST be excluded
            {"symbol": "CAMP", "name": "Camp Inc", "discovery_score": 96.0, "sources": ["unusual_options", "intraday_momentum_options"], "scanner": {"Last": 4.34, "% Change": 0.11, "Relative volume": 6.0, "Market cap": 4e8}},
            {"symbol": "CCCC", "name": "C4 Therapeutics", "discovery_score": 95.0, "sources": ["unusual_options"], "scanner": {"Last": 3.08, "% Change": 0.14, "Relative volume": 4.0, "Market cap": 3.5e8}},
            # OTC / Warrants / Preferreds / Non-optionable MUST be excluded
            {"symbol": "ABCDW", "name": "Spec Warrant", "discovery_score": 94.0, "sources": ["unusual_options"], "scanner": {"Last": 12.0, "% Change": 0.10, "Relative volume": 3.0, "Market cap": 5e8}},
            {"symbol": "BAC-PR-K", "name": "Bank of America Preferred", "discovery_score": 93.0, "sources": ["unusual_options"], "scanner": {"Last": 25.0, "% Change": 0.04, "Relative volume": 2.0, "Market cap": 5e9}},
            {"symbol": "NOOPT", "name": "No Options Corp", "discovery_score": 92.0, "optionable_hint": False, "sources": ["unusual_volume"], "scanner": {"Last": 35.0, "% Change": 0.08, "Relative volume": 5.0, "Market cap": 2e9}},
            {"symbol": "ILLIQ", "name": "Illiquid Corp", "discovery_score": 91.0, "liquidity_qualified": False, "sources": ["unusual_options"], "scanner": {"Last": 20.0, "% Change": 0.08, "Relative volume": 3.0, "Market cap": 5e8}},
            # Held non-core underlying should not waste one of the 3 fresh slots
            {"symbol": "HELDX", "name": "Already Held Co", "discovery_score": 94.0, "sources": ["unusual_options", "negative_movers"], "scanner": {"Last": 40.0, "% Change": -0.08, "Relative volume": 4.0, "Market cap": 6e9}},
            # 5 valid non-core optionable equities
            {"symbol": "SNDK", "name": "SanDisk Corp", "discovery_score": 78.0, "sources": ["unusual_options", "negative_movers", "unusual_volume"], "scanner": {"Last": 76.92, "% Change": -0.123, "Relative volume": 3.7, "Market cap": 9.9e10}},
            {"symbol": "AMTM", "name": "Amentum Holdings", "discovery_score": 74.0, "sources": ["unusual_options", "intraday_momentum_options", "unusual_volume"], "scanner": {"Last": 24.43, "% Change": 0.11, "Relative volume": 2.8, "Market cap": 5.0e9}},
            {"symbol": "COGT", "name": "Cogent Biosciences", "discovery_score": 82.0, "sources": ["unusual_options", "negative_movers", "unusual_volume"], "scanner": {"Last": 32.93, "% Change": -0.095, "Relative volume": 3.1, "Market cap": 4.9e9}},
            {"symbol": "KSS", "name": "Kohl's Corp", "discovery_score": 71.0, "sources": ["unusual_options", "negative_movers"], "scanner": {"Last": 25.26, "% Change": -0.07, "Relative volume": 2.2, "Market cap": 2.4e9}},
            {"symbol": "DKS", "name": "Dick's Sporting Goods", "discovery_score": 68.0, "sources": ["unusual_options", "intraday_momentum_options"], "scanner": {"Last": 156.05, "% Change": 0.06, "Relative volume": 2.0, "Market cap": 1.2e10}},
        ]

        picked_bear = select_dynamic_discovery_option_symbols(
            discovery_candidates={"candidates": candidates},
            core_universe=core_36,
            held_symbols=["HELDX"],
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False},
            cat_net_map={"SNDK": -0.65, "COGT": -0.50, "KSS": -0.35},
            max_slots=3,
        )
        self.assertEqual(len(picked_bear), 3)
        self.assertTrue(set(picked_bear).issubset({"SNDK", "AMTM", "COGT", "KSS", "DKS"}))
        self.assertEqual(picked_bear[0], "SNDK", "Strongest BEAR-aligned unusual_options + negative_mover should rank #1")
        for forbidden in ("MARA", "IREN", "BTC-USD", "ETH", "SOL", "TQQQ", "NVDL", "BITX", "XLEV", "CAMP", "CCCC", "ABCDW", "BAC-PR-K", "NOOPT", "ILLIQ", "HELDX"):
            self.assertNotIn(forbidden, picked_bear)

        # Deterministic repeatability & max_slots=0 boundary
        picked_repeat = select_dynamic_discovery_option_symbols(
            discovery_candidates={"candidates": candidates},
            core_universe=core_36,
            held_symbols=["HELDX"],
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False},
            cat_net_map={"SNDK": -0.65, "COGT": -0.50, "KSS": -0.35},
            max_slots=3,
        )
        self.assertEqual(picked_bear, picked_repeat)
        self.assertEqual(
            select_dynamic_discovery_option_symbols(discovery_candidates={"candidates": candidates}, core_universe=core_36, max_slots=0),
            [],
        )

    def test_02_select_dynamic_discovery_neutral_and_bull_reversal_preserve_both_directions(self) -> None:
        cands = [
            {"symbol": "BULLA", "name": "Bull One Corp", "discovery_score": 88.0, "sources": ["unusual_options", "intraday_momentum_options", "positive_movers"], "scanner": {"Last": 45.0, "% Change": 0.12, "Relative volume": 5.0, "Market cap": 8e9}},
            {"symbol": "BULLB", "name": "Bull Two Corp", "discovery_score": 86.0, "sources": ["unusual_options", "intraday_momentum_options", "positive_movers"], "scanner": {"Last": 38.0, "% Change": 0.11, "Relative volume": 4.5, "Market cap": 6e9}},
            {"symbol": "BULLC", "name": "Bull Three Corp", "discovery_score": 84.0, "sources": ["unusual_options", "intraday_momentum_options", "positive_movers"], "scanner": {"Last": 32.0, "% Change": 0.10, "Relative volume": 4.0, "Market cap": 5e9}},
            {"symbol": "BEARA", "name": "Bear One Corp", "discovery_score": 76.0, "sources": ["unusual_options", "negative_movers", "unusual_volume"], "scanner": {"Last": 52.0, "% Change": -0.09, "Relative volume": 3.2, "Market cap": 9e9}},
        ]
        # In NEUTRAL_ROTATION, BEARA must be included alongside top BULL setups so both Calls & Puts exist
        neutral_pick = select_dynamic_discovery_option_symbols(
            discovery_candidates=cands,
            core_universe=["XLF"],
            macro_regime={"regime": "NEUTRAL_ROTATION", "is_bearish": False, "is_bullish": False},
            max_slots=3,
        )
        self.assertEqual(len(neutral_pick), 3)
        self.assertIn("BULLA", neutral_pick)
        self.assertIn("BEARA", neutral_pick)

        # In intraday_bull_reversal, BOTH directions remain represented as well
        rev_pick = select_dynamic_discovery_option_symbols(
            discovery_candidates=cands,
            core_universe=["XLF"],
            macro_regime={"regime": "NEUTRAL_ROTATION", "is_bearish": False, "is_bullish": False, "intraday_bull_reversal": True},
            max_slots=3,
        )
        self.assertIn("BULLA", rev_pick)
        self.assertIn("BEARA", rev_pick)

        # Cross-author parity with universe_worker.enrich_discovery_candidate:
        # candidates emitting scanner_tags / live_scanner_tags (without duplicating into sources)
        # MUST receive full unusual_options / intraday_momentum_options / negative_movers credit!
        tag_only_cands = [
            {
                "symbol": "TGOP",
                "name": "Tag Option Mover Corp",
                "discovery_score": 72.0,
                "sources": ["fundamentals"],
                "scanner_tags": ["unusual_options", "unusual_volume"],
                "live_scanner_tags": ["intraday_momentum_options", "positive_movers"],
                "spot": 34.0,
                "pct_change": 0.08,
                "relative_volume": 3.0,
                "dollar_volume": 15_000_000.0,
                "market_cap": 3e9,
            },
            {
                "symbol": "TGDN",
                "name": "Tag Bear Mover Corp",
                "discovery_score": 72.0,
                "sources": ["fundamentals"],
                "scanner_tags": ["unusual_options", "negative_movers"],
                "live_scanner_tags": ["unusual_volume"],
                "spot": 42.0,
                "pct_change": -0.09,
                "relative_volume": 3.2,
                "dollar_volume": 20_000_000.0,
                "market_cap": 4e9,
            },
            {
                "symbol": "PLIN",
                "name": "Plain Stock No Option Tags",
                "discovery_score": 88.0,
                "sources": ["fundamentals"],
                "spot": 34.0,
                "pct_change": 0.08,
                "relative_volume": 3.0,
                "dollar_volume": 15_000_000.0,
                "market_cap": 3e9,
            },
        ]
        tag_picks = select_dynamic_discovery_option_symbols(
            discovery_candidates=tag_only_cands,
            core_universe=["XLF"],
            macro_regime={"regime": "NEUTRAL_ROTATION", "is_bearish": False, "is_bullish": False},
            max_slots=2,
        )
        self.assertEqual(set(tag_picks), {"TGOP", "TGDN"}, f"scanner_tags/live_scanner_tags must outrank untagged PLIN; got {tag_picks}")

    def test_03_options_worker_cycle_injects_3_dynamic_slots_tags_gpu_and_options_health(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            ledger, store = _init_temp_workspace(
                root,
                extra_control={"sniper_gpu_batch_cap": 10, "dynamic_discovery_option_slots": 3},
                extra_disc={"option_batch_underlyings": 2},
            )
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=24)).isoformat()

            ledger.set("account", {"equity": 3400.0, "cash": 2800.0, "buying_power": 2800.0, "positions": {}, "option_positions": {}, "quotes": {}})
            ledger.set("macro_regime", {"regime": "NEUTRAL_ROTATION", "is_bearish": False, "is_bullish": False})
            ledger.set(
                "discovery_candidates",
                {
                    "observed_at": now_s,
                    "candidates": [
                        {"symbol": "XLF", "name": "Financial SPDR", "discovery_score": 99.0, "sources": ["unusual_options"], "scanner": {"Last": 50.0, "% Change": 0.05, "Relative volume": 4.0, "Market cap": 4e10}},
                        {"symbol": "CAMP", "name": "Penny Co", "discovery_score": 98.0, "sources": ["unusual_options"], "scanner": {"Last": 4.10, "% Change": 0.12, "Relative volume": 5.0, "Market cap": 2e8}},
                        {"symbol": "SQQQ", "name": "ProShares UltraPro Short QQQ", "discovery_score": 97.0, "sources": ["unusual_options"], "scanner": {"Last": 22.0, "% Change": 0.09, "Relative volume": 5.0, "Market cap": 4e9}},
                        {"symbol": "SNDK", "name": "SanDisk Corp", "discovery_score": 86.0, "sources": ["unusual_options", "negative_movers", "unusual_volume"], "scanner": {"Last": 76.0, "% Change": -0.11, "Relative volume": 3.8, "Market cap": 9.9e10}},
                        {"symbol": "AMTM", "name": "Amentum Holdings", "discovery_score": 84.0, "sources": ["unusual_options", "intraday_momentum_options", "positive_movers"], "scanner": {"Last": 24.5, "% Change": 0.09, "Relative volume": 3.2, "Market cap": 5.0e9}},
                        {"symbol": "COGT", "name": "Cogent Biosciences", "discovery_score": 80.0, "sources": ["unusual_options", "intraday_momentum_options", "positive_movers"], "scanner": {"Last": 32.0, "% Change": 0.08, "Relative volume": 2.9, "Market cap": 4.8e9}},
                        {"symbol": "KSS", "name": "Kohl's Corp", "discovery_score": 62.0, "sources": ["unusual_options"], "scanner": {"Last": 25.0, "% Change": 0.03, "Relative volume": 1.6, "Market cap": 2.4e9}},
                    ],
                },
            )

            spots = {"XLF": 50.0, "SLV": 43.0, "MARA": 12.0, "IREN": 15.0, "WULF": 11.0, "IONQ": 26.0, "INTC": 48.0, "ASTS": 25.0, "SNDK": 76.0, "AMTM": 24.5, "COGT": 32.0}

            class _StubBroker:
                schemas = {}

                def call(self, name, args):
                    if name == "get_equity_quotes":
                        res = []
                        for s in args["symbols"]:
                            px = spots.get(s, 30.0)
                            prev = round(px * (1.03 if s == "SNDK" else 0.98), 2)
                            res.append({"quote": {"symbol": s, "bid_price": f"{px - 0.01:.2f}", "ask_price": f"{px + 0.01:.2f}", "last_trade_price": f"{px:.2f}", "previous_close": f"{prev:.2f}", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}})
                        return {"results": res}
                    if name == "get_option_chains":
                        sym = args["underlying_symbol"]
                        return {"chains": [{"id": f"ch-{sym}", "can_open_position": True, "expiration_dates": [exp_d], "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}}]}
                    if name == "get_option_quotes":
                        out = []
                        for cid in args["instrument_ids"]:
                            is_call = cid.endswith("-c")
                            out.append({
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": "1.60",
                                    "ask_price": "1.64",
                                    "previous_close_price": "1.50",
                                    "delta": "0.48" if is_call else "-0.48",
                                    "gamma": "0.05",
                                    "theta": "-0.02",
                                    "vega": "0.04",
                                    "implied_volatility": "0.42",
                                    "open_interest": 2500,
                                    "volume": 600,
                                    "updated_at": now_s,
                                }
                            })
                        return {"results": out}
                    return {}

                def pages(self, name, args, field, max_pages=100):
                    if name == "get_option_instruments":
                        sym = str(args["chain_id"]).replace("ch-", "")
                        sp = spots.get(sym, 30.0)
                        return [
                            {"id": f"cid-{sym}-c", "chain_symbol": sym, "type": "call", "strike_price": f"{sp:.2f}", "expiration_date": exp_d, "trade_value_multiplier": "100.0"},
                            {"id": f"cid-{sym}-p", "chain_symbol": sym, "type": "put", "strike_price": f"{sp:.2f}", "expiration_date": exp_d, "trade_value_multiplier": "100.0"},
                        ]
                    return []

            gpu_priced_syms = []

            class _MockPricer:
                device = "cpu"

                def fit_iv_smile_manifold(self, *_a, **_k):
                    return {}

                def condition_parameters(self, **_k):
                    return (0.045, 2.0, 0.0)

                def price_contracts_batched(self, specs, **_k):
                    for s in specs:
                        gpu_priced_syms.append(round(float(s["spot"]), 2))
                    return [
                        {
                            "mc_price": 1.82,
                            "lsm_price": 1.83,
                            "early_exercise_premium": 0.01,
                            "first_passage_tp_pop": 0.56,
                            "mc_pop": 0.56,
                            "phys_pop": 0.56,
                            "stop_out_prob": 0.25,
                            "optimal_tp_pct": 35.0,
                            "pathwise_ev_dollars": 12.0,
                            "cvar_99": -90.0,
                            "stopped_cvar_99": -40.0,
                            "vanna": 0.01,
                            "charm": -0.01,
                            "vomma": 0.001,
                            "device": "mock_cpu",
                        }
                        for _ in specs
                    ]

            worker = OptionsWorker(root, broker=_StubBroker())
            fake_gop = _types.ModuleType("gpu_options_pricer")
            fake_gop.GPUOptionsPricer = _MockPricer

            with _override_sys_modules(gpu_options_pricer=fake_gop), \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                health = worker.cycle()

            dyn_syms = health.get("dynamic_discovery_symbols") or []
            self.assertEqual(len(dyn_syms), 3)
            self.assertEqual(set(dyn_syms), {"SNDK", "AMTM", "COGT"})
            # Protected from batch_n=2 truncation: all 3 dynamic symbols AND 2 core symbols scanned!
            selected = health.get("selected_underlyings") or []
            for ds in dyn_syms:
                self.assertIn(ds, selected)
            self.assertEqual(len(selected), 5)

            od = ledger.get("option_discovery") or {}
            cands = od.get("candidates") or []
            self.assertEqual(od.get("dynamic_discovery_symbols"), dyn_syms)
            dyn_cands = [c for c in cands if c.get("discovery_source") == "dynamic_discovery"]
            core_cands = [c for c in cands if c.get("discovery_source") == "core"]
            self.assertTrue(len(dyn_cands) >= 3, f"Expected >=3 dynamic_discovery candidates, got {len(dyn_cands)}")
            self.assertTrue(len(core_cands) >= 1, "Core candidates must also be tagged discovery_source='core'")
            # All 3 dynamic symbols got GPU-enriched and clean non-colliding dynamic:<SYM> themes
            dyn_gpu_syms = {c["symbol"] for c in dyn_cands if c.get("gpu_mc_pop") is not None}
            self.assertEqual(dyn_gpu_syms, {"SNDK", "AMTM", "COGT"})
            for dc in dyn_cands:
                self.assertEqual(dc["theme"], f"dynamic:{dc['symbol']}")
            # Both calls and puts represented in NEUTRAL_ROTATION
            cand_types = {c.get("type") for c in cands}
            self.assertEqual(cand_types, {"call", "put"})

    # ------------------------------------------------------------------
    # 2. Intraday Option-Exhaustion Guard & Soft Ranking Penalty
    # ------------------------------------------------------------------

    def test_04_evaluate_contract_extracts_previous_close_variants(self) -> None:
        now_s = utcnow()
        exp_d = (date.today() + timedelta(days=24)).isoformat()
        inst = {"id": "cid-wulf", "chain_symbol": "WULF", "type": "put", "strike_price": "11.0", "expiration_date": exp_d, "trade_value_multiplier": "100.0"}

        # Direct previous_close_price (WULF $2.01 vs $1.28 -> +57.03%)
        q1 = {"bid_price": "1.95", "ask_price": "2.01", "previous_close_price": "1.28", "delta": "-0.48", "implied_volatility": "0.95", "open_interest": 1200, "volume": 400, "updated_at": now_s}
        res1 = evaluate_contract(inst, q1, 11.2, [0.02, -0.05], dte_days=24)
        self.assertAlmostEqual(res1["option_prev_close"], 1.28, places=4)
        self.assertAlmostEqual(res1["option_intraday_chg_pct"], round((2.01 - 1.28) / 1.28, 4), places=4)

        # Nested close: {'price': ...} (INTC $3.10 vs $1.50 -> +106.67%)
        q2 = {"bid_price": "3.00", "ask_price": "3.10", "close": {"price": "1.50"}, "delta": "-0.52", "implied_volatility": "0.60", "open_interest": 3000, "volume": 900, "updated_at": now_s}
        res2 = evaluate_contract({**inst, "chain_symbol": "INTC", "strike_price": "50.0"}, q2, 48.0, [0.01, -0.04], dte_days=24)
        self.assertAlmostEqual(res2["option_prev_close"], 1.50, places=4)
        self.assertAlmostEqual(res2["option_intraday_chg_pct"], round((3.10 - 1.50) / 1.50, 4), places=4)

        # Missing previous_close -> omitted cleanly (backward-compatible)
        q3 = {"bid_price": "1.60", "ask_price": "1.64", "delta": "-0.45", "implied_volatility": "0.30", "open_interest": 2000, "volume": 300, "updated_at": now_s}
        res3 = evaluate_contract(inst, q3, 11.2, [0.01, -0.02], dte_days=24)
        self.assertNotIn("option_prev_close", res3)
        self.assertNotIn("option_intraday_chg_pct", res3)

    def test_05_intraday_option_exhaustion_guard_live_2026_11_24_cases(self) -> None:
        today_d = date(2026, 11, 24)
        afternoon_et = datetime(2026, 11, 24, 13, 23, 0, tzinfo=_NY_TZ)
        early_et = datetime(2026, 11, 24, 10, 15, 0, tzinfo=_NY_TZ)
        s_cfg = {
            "tenor_min_dte": 7,
            "intraday_option_exhaustion_max_chg_pct": 0.45,
            "intraday_option_exhaustion_early_max_chg_pct": 0.55,
        }

        def _make_cand(sym: str, bid: float, ask: float, prev_close: float | None, spot: float, strike: float) -> dict:
            mid = 0.5 * (bid + ask)
            c = {
                "symbol": sym,
                "type": "put",
                "strike": strike,
                "spot": spot,
                "expiration": "2026-12-18",
                "dte_days": 24,
                "bid": bid,
                "ask": ask,
                "spread_fraction": (ask - bid) / mid,
                "long_maximum_loss_before_fees": ask * 100.0,
                "multiplier": 100.0,
                "greeks": {"delta": -0.48, "gamma": 0.05, "theta": -0.02, "iv": 0.70},
                "iv": 0.70,
                "underlying_r1": -0.03,
                "gpu_mc_price": ask + 0.10,
                "gpu_mc_pop": 0.56,
                "gpu_mc_ev": 14.0,
                "gpu_pathwise_ev": 12.0,
                "liquidity_qualified": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            if prev_close is not None:
                c["option_prev_close"] = prev_close
                c["option_intraday_chg_pct"] = round((ask - prev_close) / prev_close, 4)
            return c

        # 1. WULF 12/18 $11P @ $2.01 vs $1.28 (+57.0%) at 13:23 ET -> REJECTED!
        wulf_c = _make_cand("WULF", 1.97, 2.01, 1.28, 11.2, 11.0)
        ok_wulf = eval_option_eligibility(wulf_c, sym_name="WULF", cat_net=-0.20, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et)
        self.assertFalse(ok_wulf)
        self.assertEqual(wulf_c.get("rejection_reason"), "intraday_option_exhaustion")
        self.assertFalse(wulf_c["pre_gpu_qualified"])

        # 2. INTC $50P @ $3.10 vs $1.50 (+106.7%) at 13:23 ET -> REJECTED!
        intc_c = _make_cand("INTC", 3.00, 3.10, 1.50, 48.0, 50.0)
        ok_intc = eval_option_eligibility(intc_c, sym_name="INTC", cat_net=-0.30, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et)
        self.assertFalse(ok_intc)
        self.assertEqual(intc_c.get("rejection_reason"), "intraday_option_exhaustion")

        # 3. IREN $14P (+63.2%) at 13:23 ET -> REJECTED!
        iren_c = _make_cand("IREN", 2.48, 2.53, 1.55, 14.5, 14.0)
        ok_iren = eval_option_eligibility(iren_c, sym_name="IREN", cat_net=-0.10, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et)
        self.assertFalse(ok_iren)
        self.assertEqual(iren_c.get("rejection_reason"), "intraday_option_exhaustion")

        # 4. MARA $5.5P (+30.0%) at 13:23 ET -> PASSES cleanly!
        mara_c = _make_cand("MARA", 1.27, 1.30, 1.00, 6.0, 5.5)
        ok_mara = eval_option_eligibility(mara_c, sym_name="MARA", cat_net=-0.20, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et)
        self.assertTrue(ok_mara, f"MARA +30% should pass cleanly, got rejection={mara_c.get('rejection_reason')}")
        self.assertNotEqual(mara_c.get("rejection_reason"), "intraday_option_exhaustion")

        # 5. IONQ $25P (+6.0%) at 13:23 ET -> PASSES cleanly with 0 exhaustion penalty!
        ionq_c = _make_cand("IONQ", 2.08, 2.12, 2.00, 25.5, 25.0)
        ok_ionq = eval_option_eligibility(ionq_c, sym_name="IONQ", cat_net=-0.20, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et)
        self.assertTrue(ok_ionq)
        self.assertEqual(ionq_c["option_exhaustion_penalty"], 0.0)
        self.assertGreater(mara_c["option_exhaustion_penalty"], ionq_c["option_exhaustion_penalty"])

        # 6. Early session (< 11:00 ET, 55% cap) vs afternoon (45% cap) for a +50% move
        mid50_early = _make_cand("ASTS", 1.46, 1.50, 1.00, 24.0, 25.0)
        ok_50_early = eval_option_eligibility(mid50_early, sym_name="ASTS", cat_net=-0.15, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=early_et)
        self.assertTrue(ok_50_early, "+50% move should pass before 11:00 AM ET (< 55% early cap)")

        mid50_pm = _make_cand("ASTS", 1.46, 1.50, 1.00, 24.0, 25.0)
        ok_50_pm = eval_option_eligibility(mid50_pm, sym_name="ASTS", cat_net=-0.15, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et)
        self.assertFalse(ok_50_pm, "+50% move must be blocked after 11:00 AM ET (>= 45% afternoon cap)")
        self.assertEqual(mid50_pm.get("rejection_reason"), "intraday_option_exhaustion")

        # 7. Extreme aligned catalyst (|net_c| >= 0.85) overrides exhaustion block
        wulf_cat = _make_cand("WULF", 1.97, 2.01, 1.28, 11.2, 11.0)
        ok_wulf_cat = eval_option_eligibility(wulf_cat, sym_name="WULF", cat_net=-0.90, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et)
        self.assertTrue(ok_wulf_cat, "Extreme aligned catalyst (net_c <= -0.85) should bypass exhaustion block")

        # 8. Sub-$0.20 prev_close skipped, explicit 0 disables guard, missing prev_close untouched
        sub20 = _make_cand("IONQ", 0.90, 0.92, 0.15, 25.5, 25.0)
        self.assertTrue(eval_option_eligibility(sub20, sym_name="IONQ", cat_net=-0.10, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et))

        wulf_dis = _make_cand("WULF", 1.97, 2.01, 1.28, 11.2, 11.0)
        self.assertTrue(
            eval_option_eligibility(
                wulf_dis, sym_name="WULF", cat_net=-0.10, today_date=today_d, sniper_mode=True,
                sniper_cfg={**s_cfg, "intraday_option_exhaustion_max_chg_pct": 0}, now_dt=afternoon_et,
            )
        )

        no_prev = _make_cand("IONQ", 2.08, 2.12, None, 25.5, 25.0)
        self.assertTrue(eval_option_eligibility(no_prev, sym_name="IONQ", cat_net=-0.10, today_date=today_d, sniper_mode=True, sniper_cfg=s_cfg, now_dt=afternoon_et))

    def test_06_soft_exhaustion_penalty_ranks_fresh_contract_ahead_of_late_chase(self) -> None:
        self.assertEqual(compute_option_exhaustion_penalty(0.06), 0.0)
        self.assertEqual(compute_option_exhaustion_penalty(0.25), 0.0)
        p_30 = compute_option_exhaustion_penalty(0.30)
        p_40 = compute_option_exhaustion_penalty(0.40)
        self.assertGreater(p_30, 0.0)
        self.assertGreater(p_40, p_30)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            ledger, _store = _init_temp_workspace(
                root,
                extra_control={"options_core_universe": ["IONQ", "MARA", "WULF"], "dynamic_discovery_option_slots": 0, "sniper_gpu_batch_cap": 10},
                extra_disc={"option_batch_underlyings": 4},
            )
            today_et = datetime.now(_NY_TZ).date()
            now_dt = datetime(today_et.year, today_et.month, today_et.day, 13, 25, 0, tzinfo=_NY_TZ).astimezone(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (today_et + timedelta(days=24)).isoformat()
            ledger.set("account", {"equity": 3400.0, "cash": 2800.0, "buying_power": 2800.0, "positions": {}, "option_positions": {}, "quotes": {}})
            ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})

            # Identical option prices/spreads/Greeks/GPU EVs; ONLY previous_close_price differs:
            # IONQ: +6% (fresh), MARA: +40% (late chase soft penalty), WULF: +57% (hard blocked)
            prev_map = {"cid-IONQ": "1.89", "cid-MARA": "1.43", "cid-WULF": "1.27"}

            class _StubBrokerRank:
                schemas = {}

                def call(self, name, args):
                    if name == "get_equity_quotes":
                        return {"results": [{"quote": {"symbol": s, "bid_price": "20.00", "ask_price": "20.02", "last_trade_price": "20.01", "previous_close": "20.60", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}} for s in args["symbols"]]}
                    if name == "get_option_chains":
                        sym = args["underlying_symbol"]
                        return {"chains": [{"id": f"ch-{sym}", "can_open_position": True, "expiration_dates": [exp_d], "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}}]}
                    if name == "get_option_quotes":
                        return {
                            "results": [
                                {
                                    "quote": {
                                        "instrument_id": cid,
                                        "bid_price": "1.96",
                                        "ask_price": "2.00",
                                        "previous_close_price": prev_map[cid],
                                        "delta": "-0.48",
                                        "gamma": "0.05",
                                        "theta": "-0.02",
                                        "vega": "0.04",
                                        "implied_volatility": "0.60",
                                        "open_interest": 2500,
                                        "volume": 600,
                                        "updated_at": now_s,
                                    }
                                }
                                for cid in args["instrument_ids"]
                            ]
                        }
                    return {}

                def pages(self, name, args, field, max_pages=100):
                    if name == "get_option_instruments":
                        sym = str(args["chain_id"]).replace("ch-", "")
                        return [{"id": f"cid-{sym}", "chain_symbol": sym, "type": "put", "strike_price": "20.00", "expiration_date": exp_d, "trade_value_multiplier": "100.0"}]
                    return []

            class _EqualPricer:
                device = "cpu"
                def fit_iv_smile_manifold(self, *_a, **_k): return {}
                def condition_parameters(self, **_k): return (-0.10, 2.0, 0.0)
                def price_contracts_batched(self, specs, **_k):
                    return [
                        {
                            "mc_price": 2.15, "lsm_price": 2.16, "early_exercise_premium": 0.01,
                            "first_passage_tp_pop": 0.58, "mc_pop": 0.58, "phys_pop": 0.58,
                            "stop_out_prob": 0.22, "optimal_tp_pct": 35.0, "pathwise_ev_dollars": 15.0,
                            "cvar_99": -90.0, "stopped_cvar_99": -40.0, "vanna": 0.01, "charm": -0.01, "vomma": 0.001,
                            "device": "mock_cpu",
                        }
                        for _ in specs
                    ]

            worker = OptionsWorker(root, broker=_StubBrokerRank())
            fake_gop = _types.ModuleType("gpu_options_pricer")
            fake_gop.GPUOptionsPricer = _EqualPricer

            with _override_sys_modules(gpu_options_pricer=fake_gop), \
                 patch("trading_control.options_worker.datetime") as mock_dt, \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                mock_dt.now.side_effect = lambda tz=None: now_dt.astimezone(tz) if tz is not None else now_dt
                mock_dt.fromisoformat.side_effect = datetime.fromisoformat
                worker.cycle()

            cands = (ledger.get("option_discovery") or {}).get("candidates") or []
            by_sym = {c["symbol"]: c for c in cands}
            syms_ordered = [c["symbol"] for c in cands]
            self.assertTrue(by_sym["IONQ"]["execution_eligible"])
            self.assertTrue(by_sym["MARA"]["execution_eligible"])
            self.assertFalse(by_sym["WULF"]["execution_eligible"])
            self.assertEqual(by_sym["WULF"].get("rejection_reason"), "intraday_option_exhaustion")
            self.assertLess(
                syms_ordered.index("IONQ"),
                syms_ordered.index("MARA"),
                f"Fresh IONQ (+6%) must rank ahead of late MARA (+40%) chase; got {syms_ordered}",
            )

    # ------------------------------------------------------------------
    # 3. PortfolioGreekEngine: Crypto-Miner Cluster & Dynamic Symbols
    # ------------------------------------------------------------------

    def test_07_portfolio_greeks_crypto_miner_cluster_normalization_and_diversification(self) -> None:
        cfg_prod = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        expected_miners = {"IREN", "WULF", "MARA", "RIOT", "CLSK", "CIFR", "BITF", "HUT", "COIN", "MSTR", "IBIT"}
        self.assertTrue(expected_miners.issubset(CRYPTO_MINERS_BETA_SYMBOLS))

        # Every crypto/AI-miner peer resolves to unified crypto_miners_beta EVEN with legacy config.json themes
        for sym in expected_miners:
            self.assertEqual(DEFAULT_SYMBOL_CLUSTER_MAP.get(sym), CRYPTO_MINERS_BETA_CLUSTER)
            self.assertEqual(resolve_symbol_cluster(sym, cfg_prod), CRYPTO_MINERS_BETA_CLUSTER)

        # Diversified non-miner peers remain in their own distinct clusters
        self.assertEqual(resolve_symbol_cluster("APLD", cfg_prod), "ai_infrastructure")
        self.assertEqual(resolve_symbol_cluster("SLV", cfg_prod), "precious_metals")
        self.assertEqual(resolve_symbol_cluster("ASTS", cfg_prod), "aerospace_defense")

        eng = PortfolioGreekEngine({
            **cfg_prod,
            "crypto_miners_max_positions": 1,
            "crypto_miners_max_cluster_fraction": 0.18,
            "max_cluster_fraction": 0.28,
            "active_options_pool_nav_fraction": 0.70,
            "hard_options_loss_ceiling": 0.70,
        })
        # Reproduce exact 2026-11-24 account state: IREN open ($253, delta_usd -$1,800, legacy cluster='ai_infrastructure')
        acct_iren_open = {
            "equity": 3270.0,
            "cash": 2600.0,
            "buying_power": 2600.0,
            "option_positions": {
                "cid-iren-14p": {
                    "symbol": "IREN",
                    "quantity": 1,
                    "side": "long",
                    "cost_basis": 253.0,
                    "market_value": 253.0,
                    "delta": -0.50,
                    "theta": -0.025,
                    "spot": 14.5,
                    "delta_usd": -1800.0,
                    "cluster": "ai_infrastructure",
                }
            },
        }
        greeks = eng.calculate_portfolio_greeks(acct_iren_open)
        self.assertIn(CRYPTO_MINERS_BETA_CLUSTER, greeks["cluster_allocations"])
        self.assertAlmostEqual(greeks["cluster_allocations"][CRYPTO_MINERS_BETA_CLUSTER], 253.0, places=2)
        self.assertEqual(greeks["cluster_counts"][CRYPTO_MINERS_BETA_CLUSTER], 1)

        # Attempting to add WULF ($201, delta_usd -$1,700, even with legacy theme='ai_infrastructure') -> BLOCKED!
        wulf_intent = OrderIntent(
            ref_id="wulf-2nd-miner", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="WULF",
            side="buy", quantity=1, limit_price=2.01, effect="open", strategy_id="sniper",
            direction="debit", planned_loss=201.0, maximum_loss=201.0, theme="ai_infrastructure",
            quote={"dte": 24, "delta": -0.50, "theta": -0.02, "spot": 11.2, "delta_usd": -1700.0, "session_date": "2026-11-24"},
        )
        ok_wulf, rsn_wulf, _ = eng.evaluate_greek_admission(greeks, wulf_intent, acct_iren_open, regime="BEAR_DEFENSIVE")
        self.assertFalse(ok_wulf, "2nd correlated crypto-miner WULF must be blocked while IREN is open")
        self.assertIn(CRYPTO_MINERS_BETA_CLUSTER, rsn_wulf)

        # Attempting to add MARA or RIOT while IREN is open -> also BLOCKED!
        for peer_sym in ("MARA", "RIOT", "CLSK"):
            peer_intent = OrderIntent(
                ref_id=f"{peer_sym}-2nd", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol=peer_sym,
                side="buy", quantity=1, limit_price=1.50, effect="open", strategy_id="sniper",
                direction="debit", planned_loss=150.0, maximum_loss=150.0, theme="crypto_digital_assets",
                quote={"dte": 24, "delta": -0.45, "theta": -0.02, "spot": 12.0, "delta_usd": -1200.0, "session_date": "2026-11-24"},
            )
            ok_p, rsn_p, _ = eng.evaluate_greek_admission(greeks, peer_intent, acct_iren_open, regime="BEAR_DEFENSIVE")
            self.assertFalse(ok_p, f"{peer_sym} should be blocked while IREN is open")
            self.assertIn(CRYPTO_MINERS_BETA_CLUSTER, rsn_p)

        # Diversified puts (ASTS, APLD, SLV) MUST be ADMITTED cleanly alongside IREN!
        for div_sym, div_theme in (("ASTS", "aerospace_defense"), ("APLD", "ai_infrastructure"), ("SLV", "precious_metals")):
            div_intent = OrderIntent(
                ref_id=f"div-{div_sym}", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol=div_sym,
                side="buy", quantity=1, limit_price=1.90, effect="open", strategy_id="sniper",
                direction="debit", planned_loss=190.0, maximum_loss=190.0, theme=div_theme,
                quote={"dte": 24, "delta": -0.45, "theta": -0.02, "spot": 28.0, "delta_usd": -900.0, "session_date": "2026-11-24"},
            )
            ok_d, rsn_d, _ = eng.evaluate_greek_admission(greeks, div_intent, acct_iren_open, regime="BEAR_DEFENSIVE")
            self.assertTrue(ok_d, f"Diversified {div_sym} should pass alongside IREN; got {rsn_d}")

        # When NO crypto-miner position is held, the 1st crypto-miner (IREN) passes cleanly!
        acct_empty = {"equity": 3270.0, "cash": 2850.0, "buying_power": 2850.0, "option_positions": {}}
        greeks_empty = eng.calculate_portfolio_greeks(acct_empty)
        iren_first = OrderIntent(
            ref_id="iren-1st", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="IREN",
            side="buy", quantity=1, limit_price=2.53, effect="open", strategy_id="sniper",
            direction="debit", planned_loss=253.0, maximum_loss=253.0, theme="ai_infrastructure",
            quote={"dte": 24, "delta": -0.50, "theta": -0.025, "spot": 14.5, "delta_usd": -1800.0, "session_date": "2026-11-24"},
        )
        ok_first, rsn_first, _ = eng.evaluate_greek_admission(greeks_empty, iren_first, acct_empty, regime="BEAR_DEFENSIVE")
        self.assertTrue(ok_first, f"First crypto-miner entry should pass cleanly; got {rsn_first}")

    def test_08_portfolio_greeks_dynamic_discovery_symbols_no_collisions_and_safe_beta(self) -> None:
        cfg_prod = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        # Unknown dynamic discovery symbols resolve to non-colliding dynamic:<SYM> clusters & finite default beta
        self.assertEqual(resolve_symbol_cluster("SNDK", cfg_prod), "dynamic:SNDK")
        self.assertEqual(resolve_symbol_cluster("AMTM", cfg_prod), "dynamic:AMTM")
        self.assertEqual(resolve_symbol_cluster("COGT", cfg_prod), "dynamic:COGT")
        self.assertEqual(resolve_symbol_cluster(""), "unclassified")

        self.assertAlmostEqual(resolve_symbol_beta("SNDK"), DEFAULT_DYNAMIC_SYMBOL_BETA, places=4)
        self.assertAlmostEqual(resolve_symbol_beta("SNDK", beta_override=float("nan")), DEFAULT_DYNAMIC_SYMBOL_BETA, places=4)
        self.assertAlmostEqual(resolve_symbol_beta("SNDK", beta_override=1.65), 1.65, places=4)
        self.assertGreater(resolve_symbol_beta("IREN"), 2.0)

        eng = PortfolioGreekEngine({
            **cfg_prod,
            "crypto_miners_max_positions": 1,
            "crypto_miners_max_cluster_fraction": 0.18,
            "max_cluster_fraction": 0.28,
            "active_options_pool_nav_fraction": 0.70,
            "hard_options_loss_ceiling": 0.70,
        })
        # Hold $400 of dynamic discovery symbol SNDK (with omitted beta_spy and theme='unclassified')
        acct_dyn = {
            "equity": 3474.0,
            "cash": 2600.0,
            "buying_power": 2600.0,
            "option_positions": {
                "cid-sndk": {
                    "symbol": "SNDK",
                    "quantity": 2,
                    "side": "long",
                    "cost_basis": 400.0,
                    "market_value": 400.0,
                    "delta": -0.45,
                    "theta": -0.02,
                    "spot": 20.0,
                    "cluster": "unclassified",
                }
            },
        }
        greeks_dyn = eng.calculate_portfolio_greeks(acct_dyn)
        self.assertIn("dynamic:SNDK", greeks_dyn["cluster_allocations"])
        self.assertTrue(math.isfinite(greeks_dyn["net_spy_beta_delta_usd"]))
        # 2 * 100 * -0.45 * 1.25 * 20.0 = -2250.0
        self.assertAlmostEqual(greeks_dyn["net_spy_beta_delta_usd"], -2250.0, places=2)

        # Adding a DIFFERENT dynamic discovery symbol AMTM ($350) MUST NOT collide with SNDK!
        amtm_intent = OrderIntent(
            ref_id="dyn-amtm", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="AMTM",
            side="buy", quantity=1, limit_price=3.50, effect="open", strategy_id="sniper",
            direction="debit", planned_loss=350.0, maximum_loss=350.0, theme=None,
            quote={"dte": 24, "delta": -0.45, "theta": -0.02, "spot": 24.0, "session_date": "2026-11-24"},
        )
        ok_amtm, rsn_amtm, _ = eng.evaluate_greek_admission(greeks_dyn, amtm_intent, acct_dyn, regime="BEAR_DEFENSIVE")
        self.assertTrue(ok_amtm, f"Distinct dynamic symbol AMTM must not collide with SNDK; got {rsn_amtm}")

        # Stacking a SECOND position on the SAME dynamic discovery symbol SNDK ($400 + $350 = $750 > $680.90) IS blocked!
        sndk_2nd = OrderIntent(
            ref_id="dyn-sndk-2", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="SNDK",
            side="buy", quantity=1, limit_price=3.50, effect="open", strategy_id="sniper",
            direction="debit", planned_loss=350.0, maximum_loss=350.0, theme=None,
            quote={"dte": 24, "delta": -0.45, "theta": -0.02, "spot": 20.0, "session_date": "2026-11-24"},
        )
        ok_sndk2, rsn_sndk2, _ = eng.evaluate_greek_admission(greeks_dyn, sndk_2nd, acct_dyn, regime="BEAR_DEFENSIVE")
        self.assertFalse(ok_sndk2, "Stacking >28% pool cap into the SAME dynamic:SNDK cluster must be blocked")
        self.assertIn("dynamic:SNDK", rsn_sndk2)


if __name__ == "__main__":
    unittest.main()
