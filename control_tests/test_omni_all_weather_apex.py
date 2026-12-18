"""OMNI-APEX All-Weather Trinity — End-to-End Production Verification Suite.

Verifies:
  1. Live config.json OMNI-APEX invariants (Trinity weights, EOD-only 15:35-15:58 ET, <$2,500 options pause,
     midday panic kill, C>SMA200 quality filter, 50% single-slot cap, all 21 ETFs in themes & symbols, FINRA $2,000 intact).
  2. Deterministic multi-regime verification of `omni_all_weather_engine.py`:
     - Prime Contango Bull -> TQQQ/UPRO + Trend-Gated TMF/GLD
     - Crisis / Bear Defense -> UUP/XLP (zero long equity knife-catching)
     - 1-Day Bear Capitulation Reflex -> TQQQ + TLT on RSI10<=31 & RSI2<=12
  3. All 4 Live Bleed Fixes:
     - Midday 11:30 ET panic override blocked
     - C < SMA200 CAP_SPRING blocked
     - Negative `llm_earnings` (direction <= -0.50) hard veto
     - Single-leg long options paused below $2,500 NAV
  4. Full Controller E2E replay at $1,183.74:
     - Zero midday trades at 11:30 ET
     - Clean EOD (15:45 ET) legacy FISV/PATH T+1 rotation (SELL first, then BUY whole shares of UUP/XLP)
     - Strict FINRA <$2,000 PDT T+0 lock (refuses to sell same-day bought position)
     - Catastrophic-only stop protection (-12% 1x/2x, -18% 3x) — immune to destructive tight -2.2%/-7.5% stops
  5. Live `database/control.db` policy manifest hash authorization check for all 3 production models.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zoneinfo

import numpy as np

from trading_control.cli import authorize_policy
from trading_control.ledger import Ledger
from trading_control.omni_all_weather_engine import (
    OMNI_APEX_SIGNAL_SYMBOLS,
    compute_omni_all_weather_target,
    plan_omni_rebalance_orders,
)
from trading_control.pattern_shape_engine import (
    evaluate_osint_pattern_modifier,
    scan_pattern_shape_signals,
)
from trading_control.service import Controller
from trading_control.types import compute_policy_manifest, utcnow, validate_control_config

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_CFG_PATH = REPO_ROOT / "trading_control" / "config.json"
NY_TZ = zoneinfo.ZoneInfo("America/New_York")


def _make_panel(n_days: int = 280, scenario: str = "bull") -> dict:
    """Builds a deterministic 280-day 21-ETF panel for exact regime verification."""
    syms = list(OMNI_APEX_SIGNAL_SYMBOLS)
    idx = {s: i for i, s in enumerate(syms)}
    M = len(syms)
    d0 = datetime(2025, 11, 1, tzinfo=timezone.utc)
    dates = []
    cur = d0
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.year * 10000 + cur.month * 100 + cur.day)
        cur += timedelta(days=1)
    D = np.asarray(dates, dtype=np.int32)
    C = np.full((n_days, M), 100.0, dtype=np.float64)

    # Set clean realistic starting prices
    starts = {
        "SPY": 650.0, "QQQ": 580.0, "EFA": 95.0, "EEM": 55.0, "LQD": 105.0,
        "IEF": 90.0, "TLT": 82.0, "SHY": 81.0, "VIXY": 20.0, "SMH": 380.0,
        "GLD": 310.0, "XLE": 60.0, "UUP": 29.0, "XLP": 85.0, "XLU": 42.0,
        "TQQQ": 55.0, "UPRO": 115.0, "QLD": 72.0, "SSO": 60.0, "SOXL": 35.0, "TMF": 28.0,
    }
    for s, p0 in starts.items():
        C[:, idx[s]] = p0

    t_arr = np.arange(n_days, dtype=np.float64)
    if scenario == "bull":
        # Smooth low-vol bull uptrend across all 4 canaries + VIXY contango decay + TLT uptrend
        # Mild periodic pullbacks keep RSI10(TQQQ) healthy (~60-68, well below 80 blowoff threshold!)
        for s, drift in [
            ("SPY", 0.0007), ("QQQ", 0.0009), ("EFA", 0.0005), ("EEM", 0.0005), ("LQD", 0.0003),
            ("SMH", 0.0010), ("TQQQ", 0.0024), ("UPRO", 0.0019), ("QLD", 0.0016), ("SSO", 0.0013),
            ("SOXL", 0.0026), ("TLT", 0.0004), ("TMF", 0.0011), ("GLD", 0.0002), ("XLE", 0.0002),
            ("SHY", 0.0001), ("IEF", 0.0002), ("UUP", -0.0001), ("XLP", 0.0002), ("XLU", 0.0001),
            ("VIXY", -0.0012),
        ]:
            C[:, idx[s]] = starts[s] * np.exp(drift * t_arr + 0.006 * np.sin(t_arr * 1.1))
        # Ensure final 3 days have a tiny healthy breather so TQQQ RSI10 is ~60 (not >=80 blowoff!)
        C[-3, idx["TQQQ"]] *= 0.990
        C[-2, idx["TQQQ"]] *= 0.988
        C[-1, idx["TQQQ"]] = C[-2, idx["TQQQ"]] * 1.004
    elif scenario == "crisis":
        # Clear bear market: equities & EFA/EEM/LQD down, VIXY spiking, UUP & XLP trending cleanly UP!
        for s, drift in [
            ("SPY", -0.0006), ("QQQ", -0.0009), ("EFA", -0.0007), ("EEM", -0.0010), ("LQD", -0.0002),
            ("SMH", -0.0011), ("TQQQ", -0.0025), ("UPRO", -0.0018), ("QLD", -0.0017), ("SSO", -0.0012),
            ("SOXL", -0.0030), ("TLT", -0.0002), ("TMF", -0.0006), ("GLD", -0.0003), ("XLE", -0.0004),
            ("SHY", 0.00005), ("IEF", -0.0001), ("UUP", 0.0006), ("XLP", 0.0005), ("XLU", -0.0002),
            ("VIXY", 0.0015),
        ]:
            C[:, idx[s]] = starts[s] * np.exp(drift * t_arr + 0.0015 * np.sin(t_arr * 0.5))
        # Ensure last bar is NOT extreme RSI2<=12 washout so steady-state CRISIS_DEF holds cleanly
        C[-2, idx["QQQ"]] *= 1.005
        C[-1, idx["QQQ"]] = C[-2, idx["QQQ"]] * 1.006
        C[-1, idx["TQQQ"]] = C[-2, idx["TQQQ"]] * 1.018
    elif scenario == "bear_reflex":
        # Bear market (< SMA200) with sudden 5-day capitulation washout (RSI10(TQQQ)<=31 & RSI2(QQQ)<=12) + TLT uptrend!
        for s, drift in [
            ("SPY", -0.0005), ("QQQ", -0.0007), ("EFA", -0.0006), ("EEM", -0.0008), ("LQD", -0.0002),
            ("SMH", -0.0008), ("TQQQ", -0.0018), ("UPRO", -0.0015), ("QLD", -0.0014), ("SSO", -0.0010),
            ("SOXL", -0.0022), ("TLT", 0.0005), ("TMF", 0.0014), ("GLD", 0.0001), ("XLE", -0.0003),
            ("SHY", 0.00005), ("IEF", 0.0002), ("UUP", 0.0004), ("XLP", 0.0002), ("XLU", 0.0001),
            ("VIXY", 0.0015),
        ]:
            C[:, idx[s]] = starts[s] * np.exp(drift * t_arr)
        # Apply sharp 6-day washout into final bar so RSI10(TQQQ) <= 25 and RSI2(QQQ) <= 5!
        for k in range(6):
            ti = n_days - 6 + k
            C[ti, idx["SPY"]] = C[ti - 1, idx["SPY"]] * 0.982
            C[ti, idx["QQQ"]] = C[ti - 1, idx["QQQ"]] * 0.975
            C[ti, idx["TQQQ"]] = C[ti - 1, idx["TQQQ"]] * 0.925

    return {
        "symbols": syms,
        "idx": idx,
        "dates_yyyymmdd": D,
        "close": C,
        "live_prices_used": {s: float(C[-1, idx[s]]) for s in syms},
        "today_et": f"{D[-1]//10000:04d}-{(D[-1]//100)%100:02d}-{D[-1]%100:02d}",
    }


def _seed_bars_db(db_path: Path, panel: dict, extra_stocks: dict | None = None) -> None:
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS bars ("
            "symbol TEXT, as_of TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS catalysts ("
            "id TEXT, symbol TEXT, kind TEXT, direction REAL, score REAL, observed_at TEXT, expires_at TEXT, payload TEXT)"
        )
        conn.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute(
            "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
            ("discovery_veto_status", json.dumps({"available": True, "stale": False, "observed_at": utcnow()})),
        )
        syms = panel["symbols"]
        D = panel["dates_yyyymmdd"]
        C = panel["close"]
        rows = []
        for si, s in enumerate(syms):
            for ti in range(len(D)):
                d_int = int(D[ti])
                d_iso = f"{d_int//10000:04d}-{(d_int//100)%100:02d}-{d_int%100:02d}T21:00:00+00:00"
                cl = float(C[ti, si])
                rows.append((s, d_iso, cl, cl * 1.005, cl * 0.995, cl, 5_000_000.0))
        if extra_stocks:
            for s, srows in extra_stocks.items():
                for d_s, o, h, l, c, v in srows:
                    rows.append((s, f"{d_s}T21:00:00+00:00", o, h, l, c, v))
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?)", rows)
    conn.close()


class _FakeOmniBroker:
    schemas = {"get_equity_quotes": {}, "place_equity_order": {}, "review_equity_order": {}}

    def __init__(self, quotes: dict[str, dict]):
        self._quotes = quotes
        self.submitted: list[dict] = []

    def call(self, name: str, args: dict):
        if name == "get_equity_quotes":
            out = []
            for s in (args.get("symbols") or []):
                q = self._quotes.get(s)
                if q:
                    out.append({
                        "quote": {
                            "symbol": s,
                            "state": "active",
                            "has_traded": True,
                            "bid_price": q["bid"],
                            "ask_price": q["ask"],
                            "last_trade_price": q.get("last", q["bid"]),
                            "venue_bid_time": q["observed_at"],
                            "venue_ask_time": q["observed_at"],
                            "previous_close": q.get("previous_close", q["bid"]),
                        }
                    })
            return {"results": out}
        if name == "review_equity_order":
            return {"order_checks": {}}
        if name == "place_equity_order":
            self.submitted.append(dict(args))
            return {
                "order": {
                    "id": f"omni-ord-{len(self.submitted)}",
                    "state": "filled",
                    "symbol": args.get("symbol"),
                    "side": args.get("side"),
                    "quantity": args.get("quantity"),
                    "price": args.get("price"),
                }
            }
        return {}


class TestOmniAllWeatherApex(unittest.TestCase):
    def setUp(self) -> None:
        self.live_cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))

    def test_01_live_config_omni_apex_invariants(self) -> None:
        validate_control_config(self.live_cfg, require_core_keys=True)
        # OMNI-APEX active & primary allocator
        self.assertTrue(bool(self.live_cfg.get("omni_all_weather_enabled")))
        self.assertTrue(bool(self.live_cfg.get("omni_all_weather_primary_allocator")))
        self.assertEqual(str(self.live_cfg.get("omni_all_weather_model_version")), "omni_all_weather_v1")
        self.assertAlmostEqual(float(self.live_cfg["omni_pillar_h3b_weight"]), 0.55, places=4)
        self.assertAlmostEqual(float(self.live_cfg["omni_pillar_l1b_weight"]), 0.25, places=4)
        self.assertAlmostEqual(float(self.live_cfg["omni_pillar_tsmom_weight"]), 0.20, places=4)
        self.assertEqual(int(self.live_cfg["omni_eod_start_et_minutes"]), 935)
        self.assertEqual(int(self.live_cfg["omni_eod_end_et_minutes"]), 958)
        # Options NAV floor ($500 cash-backed) + tactical alongside OMNI + live bleed invariants
        self.assertGreaterEqual(float(self.live_cfg["options_min_nav_usd"]), 500.0)
        self.assertLessEqual(float(self.live_cfg["options_min_nav_usd"]), 1000.0)
        self.assertTrue(bool(self.live_cfg.get("high_score_equity_allow_alongside_omni")))
        self.assertTrue(bool(self.live_cfg.get("high_score_equity_allow_sub2k_swing")))
        self.assertFalse(bool(self.live_cfg["pattern_shape_allow_midday_panic_override"]))
        self.assertTrue(bool(self.live_cfg["pattern_shape_require_above_sma200"]))
        self.assertLessEqual(float(self.live_cfg["pattern_shape_max_single_slot_nav_fraction"]), 0.50)
        self.assertGreaterEqual(int(self.live_cfg["pattern_shape_live_bar_start_et_minutes"]), 935)
        # FINRA Rule 4210 floor strictly preserved
        self.assertEqual(float(self.live_cfg["intraday_margin_min_equity_usd"]), 2000.0)
        # All 21 OMNI-APEX ETFs registered in themes & symbols
        themes = self.live_cfg.get("themes") or {}
        symbols = set(self.live_cfg.get("symbols") or [])
        for sym in OMNI_APEX_SIGNAL_SYMBOLS:
            self.assertIn(sym, themes, f"{sym} missing from config.json['themes']")
            self.assertIn(sym, symbols, f"{sym} missing from config.json['symbols']")

    def test_02_omni_engine_bull_crisis_and_bear_reflex_regimes(self) -> None:
        # 1. Prime Contango Bull -> holds levered equity (TQQQ/UPRO/SOXL) + convex hedge (TMF)
        res_bull = compute_omni_all_weather_target(REPO_ROOT, config=self.live_cfg, panel_override=_make_panel(280, "bull"))
        self.assertIsNotNone(res_bull)
        self.assertEqual(res_bull["regime"], "BULL_PRIME")
        self.assertEqual(res_bull["canaries_green"], 4)
        tw_bull = res_bull["target_weights"]
        self.assertGreater(tw_bull.get("TQQQ", 0.0) + tw_bull.get("UPRO", 0.0) + tw_bull.get("SOXL", 0.0), 0.50)
        self.assertLessEqual(len(tw_bull), 3)

        # 2. Crisis Defense -> ZERO leveraged equities, allocates to UUP / XLP safe havens!
        res_crisis = compute_omni_all_weather_target(REPO_ROOT, config=self.live_cfg, panel_override=_make_panel(280, "crisis"))
        self.assertIsNotNone(res_crisis)
        self.assertEqual(res_crisis["regime"], "CRISIS_DEF")
        self.assertEqual(res_crisis["canaries_green"], 0)
        tw_crisis = res_crisis["target_weights"]
        self.assertEqual(tw_crisis.get("TQQQ", 0.0) + tw_crisis.get("UPRO", 0.0) + tw_crisis.get("QLD", 0.0), 0.0)
        self.assertGreater(tw_crisis.get("UUP", 0.0), 0.30)
        self.assertGreater(tw_crisis.get("XLP", 0.0), 0.20)

        # 3. Bear Capitulation Reflex -> fires TQQQ + TLT bounce on historic washout!
        res_ref = compute_omni_all_weather_target(REPO_ROOT, config=self.live_cfg, panel_override=_make_panel(280, "bear_reflex"))
        self.assertIsNotNone(res_ref)
        self.assertEqual(res_ref["regime"], "BEAR_REFLEX")
        tw_ref = res_ref["target_weights"]
        self.assertGreater(tw_ref.get("TQQQ", 0.0), 0.25)

    def test_03_live_bleed_fixes_midday_block_sma200_and_negative_earnings_veto(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            panel = _make_panel(280, "crisis")
            # Add a secular-downtrend stock (C < SMA200) that triggers DOUBLE_FLUSH + negative llm_earnings (-1.0)
            d_end = datetime(2026, 12, 9, tzinfo=timezone.utc)
            stk_rows = []
            for k in range(240):
                ds = (d_end - timedelta(days=239 - k)).strftime("%Y-%m-%d")
                px = 20.0 - 0.04 * k  # steady downtrend from $20 -> $10.40 (well below SMA200!)
                stk_rows.append((ds, px, px * 1.01, px * 0.99, px, 5_000_000.0))
            stk_rows[-2] = (stk_rows[-2][0], 10.50, 10.55, 9.85, 9.90, 9_500_000.0)
            stk_rows[-1] = (stk_rows[-1][0], 9.85, 9.90, 9.25, 9.30, 12_000_000.0)
            _seed_bars_db(root / "database/discovery.db", panel, extra_stocks={"KNIFE": stk_rows})

            # Seed fresh negative llm_earnings catalyst (like PATH -1.00 dump)
            conn = sqlite3.connect(root / "database/discovery.db")
            with conn:
                conn.execute(
                    "INSERT INTO catalysts VALUES ('e1','KNIFE','llm_earnings',-1.0,0.95,'2026-12-10T12:00:00+00:00','2026-12-17T12:00:00+00:00','{}')"
                )
            conn.close()

            # 1. Negative earnings hard veto fires!
            omod = evaluate_osint_pattern_modifier(root / "database/discovery.db", "KNIFE", "long", as_of_date="2026-12-10")
            self.assertTrue(omod["hard_negative_earnings_veto"])
            self.assertIn("neg:llm_earnings", omod["osint_tags"])

            # 2. Midday 11:30 ET deep flush MUST NOT activate live bar when midday override is disabled!
            now_mid = datetime(2026, 12, 10, 11, 30, tzinfo=NY_TZ)
            live_q = {
                "SPY": {"bid": 540.0, "ask": 540.1, "last_trade_price": 540.05, "previous_close": 555.0},
                "QQQ": {"bid": 440.0, "ask": 440.1, "last_trade_price": 440.05, "previous_close": 456.0},
                "KNIFE": {"bid": 8.70, "ask": 8.72, "last_trade_price": 8.71, "open": 9.25, "high": 9.26, "low": 8.69, "previous_close": 9.30, "volume": 15_000_000},
            }
            res_mid = scan_pattern_shape_signals(
                root / "database/discovery.db",
                symbols=["SPY", "QQQ", "KNIFE"],
                live_quotes=live_q,
                now_et=now_mid,
                config=self.live_cfg,
            )
            self.assertFalse(res_mid["market_context"]["use_live_bar"])
            self.assertEqual(res_mid["equity_candidates"], [])

            # 3. Even at 15:45 ET EOD, KNIFE (C < SMA200 + neg earnings) is strictly blocked!
            now_eod = datetime(2026, 12, 10, 15, 45, tzinfo=NY_TZ)
            res_eod = scan_pattern_shape_signals(
                root / "database/discovery.db",
                symbols=["SPY", "QQQ", "KNIFE"],
                live_quotes=live_q,
                now_et=now_eod,
                config=self.live_cfg,
            )
            self.assertTrue(res_eod["market_context"]["use_live_bar"])
            self.assertEqual(res_eod["equity_candidates"], [])

    def test_04_options_nav_gate_blocks_below_floor_and_unlocks_above_500(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            cfg["omni_all_weather_enabled"] = False
            cfg["pattern_shape_autonomy_enabled"] = False
            cfg["high_score_equity_intraday_enabled"] = False
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _seed_bars_db(root / "database/discovery.db", _make_panel(280, "bull"))

            broker = _FakeOmniBroker({})
            ctrl = Controller(root, broker)
            authorize_policy(
                ctrl.ledger, cfg, version="options_breakout_v1", asset="option",
                strategy_id="options_momentum_breakout", reference="test-opt-nav-gate", status="production",
            )
            ctrl.ledger.set("option_discovery", {
                "observed_at": utcnow(),
                "candidates": [{"symbol": "SPY", "contract_id": "spy-c-1", "option_type": "call", "ask": 2.0, "bid": 1.98, "strike": 700.0}],
            })
            now_et = datetime(2026, 12, 11, 11, 0, tzinfo=NY_TZ)
            sess = {
                "open": True, "session": "2026-12-11", "market_hours": "regular_hours",
                "is_extended": False, "mins_since_open": 90.0,
                "observed_at": now_et.astimezone(timezone.utc).isoformat(),
            }
            # 1) Below options_min_nav_usd ($450 < $500) -> strictly paused (compute_dynamic_options_risk_profile NOT called)
            acct_tiny = {
                "account_number": cfg["account_number"], "complete": True, "source": "robinhood", "synthetic": False,
                "equity": 450.0, "cash": 450.0, "buying_power": 450.0, "unsettled_funds": 0.0,
                "account_type": "limited_margin", "limited_margin": True, "option_level": "option_level_2",
                "positions": {}, "option_positions": {}, "option_exposure": {}, "theme_exposure": {},
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "orders": [], "quotes": {},
                "observed_at": utcnow(), "received_at": utcnow(),
            }
            with patch("trading_control.service.market_session", return_value=sess), \
                 patch.object(ctrl, "compute_dynamic_options_risk_profile", wraps=ctrl.compute_dynamic_options_risk_profile) as spy_dyn_tiny:
                props_tiny = ctrl._screen_entries_impl(acct_tiny)
            self.assertEqual(props_tiny, [])
            self.assertEqual(spy_dyn_tiny.call_count, 0)

            # 2) Above options_min_nav_usd ($1,153.39 >= $500) -> passes NAV gate and enters options evaluation!
            acct_live_nav = {
                **acct_tiny,
                "equity": 1153.39, "cash": 452.12, "buying_power": 452.12,
            }
            with patch("trading_control.service.market_session", return_value=sess), \
                 patch.object(ctrl, "compute_dynamic_options_risk_profile", wraps=ctrl.compute_dynamic_options_risk_profile) as spy_dyn_ok:
                ctrl._screen_entries_impl(acct_live_nav)
            self.assertGreaterEqual(spy_dyn_ok.call_count, 1)
            dyn_prof = ctrl.compute_dynamic_options_risk_profile(acct_live_nav)
            self.assertGreaterEqual(float(dyn_prof["per_opt_budget"]), 250.0)

    def test_05_controller_e2e_omni_eod_rotation_pdt_lock_and_catastrophic_stop_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            panel = _make_panel(280, "crisis")
            _seed_bars_db(root / "database/discovery.db", panel)

            now_iso = utcnow()
            quotes = {}
            for s in OMNI_APEX_SIGNAL_SYMBOLS:
                px = round(float(panel["close"][-1, panel["idx"][s]]), 2)
                quotes[s] = {"symbol": s, "bid": round(px - 0.01, 2), "ask": round(px + 0.01, 2), "last": px, "previous_close": px, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
            quotes["FISV"] = {"symbol": "FISV", "bid": 49.15, "ask": 49.19, "last": 49.17, "previous_close": 48.78, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
            quotes["PATH"] = {"symbol": "PATH", "bid": 9.29, "ask": 9.31, "last": 9.30, "previous_close": 9.32, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}

            broker = _FakeOmniBroker(quotes)
            ctrl = Controller(root, broker)
            for ver, asset, strat in [
                ("omni_all_weather_v1", "equity", "omni_all_weather_trinity"),
                ("pattern_shape_fast_hard_v1", "equity", "pattern_shape_swing"),
            ]:
                authorize_policy(ctrl.ledger, cfg, version=ver, asset=asset, strategy_id=strat, reference="test-e2e-omni", status="production")

            # Legacy positions from Thu Dec 10 (T+1 PDT-free on Fri Dec 11!)
            base_acct = {
                "account_number": cfg["account_number"], "complete": True, "source": "robinhood", "synthetic": False,
                "equity": 1183.74, "cash": 1.03, "buying_power": 1.03, "unsettled_funds": 0.0,
                "account_type": "limited_margin", "limited_margin": True, "option_level": "option_level_2",
                "positions": {
                    "FISV": {"symbol": "FISV", "quantity": 18.0, "sellable": 18.0, "average_cost": 49.445, "market_value": 885.06},
                    "PATH": {"symbol": "PATH", "quantity": 32.0, "sellable": 32.0, "average_cost": 9.42, "market_value": 297.60},
                },
                "option_positions": {}, "option_exposure": {}, "theme_exposure": {},
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "orders": [], "quotes": quotes,
                "observed_at": now_iso, "received_at": now_iso,
            }

            # 1. Midday 11:30 ET -> ZERO trades (EOD-only OMNI, pattern_shape deferred, options paused!)
            fri_mid = datetime(2026, 12, 11, 11, 30, tzinfo=NY_TZ)
            sess_mid = {"open": True, "session": "2026-12-11", "market_hours": "regular_hours", "is_extended": False, "mins_since_open": 120.0, "observed_at": fri_mid.astimezone(timezone.utc).isoformat()}
            with patch("trading_control.service.market_session", return_value=sess_mid):
                props_mid = ctrl._screen_entries_impl(base_acct)
            self.assertEqual(props_mid, [])
            self.assertEqual(broker.submitted, [])

            # 2. EOD 15:45 ET -> Cycle 1 sells legacy FISV cleanly (T+1 PDT-free!)
            fri_eod = datetime(2026, 12, 11, 15, 45, tzinfo=NY_TZ)
            sess_eod = {"open": True, "session": "2026-12-11", "market_hours": "regular_hours", "is_extended": False, "mins_since_open": 375.0, "observed_at": fri_eod.astimezone(timezone.utc).isoformat()}
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props_c1 = ctrl._screen_entries_impl(base_acct)
            self.assertEqual(len(props_c1), 1)
            self.assertEqual(props_c1[0]["side"], "sell")
            self.assertEqual(props_c1[0]["symbol"], "FISV")
            self.assertEqual(props_c1[0]["result"]["state"], "filled")

            # 3. EOD 15:46 ET -> After FISV + PATH sold, cash=$1,183.74 -> allocates whole shares to UUP & XLP!
            acct_cash = copy.deepcopy(base_acct)
            acct_cash["positions"] = {}
            acct_cash["cash"] = 1183.74
            acct_cash["buying_power"] = 1183.74
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props_c2 = ctrl._screen_entries_impl(acct_cash)
            self.assertEqual(len(props_c2), 1)
            self.assertEqual(props_c2[0]["side"], "buy")
            self.assertIn(props_c2[0]["symbol"], ("UUP", "XLP"))
            self.assertEqual(props_c2[0]["result"]["state"], "filled")
            first_sym = props_c2[0]["symbol"]
            first_qty = int(props_c2[0]["quantity"])
            first_px = float(props_c2[0]["limit_price"])

            # 4. PDT T+0 Lock verification: if target suddenly flips to CASH on same day T+0, UUP/XLP MUST NOT BE SOLD!
            plan_pdt = plan_omni_rebalance_orders(
                {},
                equity=1183.74,
                avail_cash=0.0,
                positions={first_sym: {"symbol": first_sym, "quantity": first_qty, "sellable": first_qty, "average_cost": first_px, "market_value": first_qty * first_px}},
                quotes=quotes,
                pdt_locked_symbols=[first_sym],
            )
            self.assertEqual(plan_pdt["sells"], [])
            self.assertTrue(any(s["reason"] == "finra_pdt_t0_locked" for s in plan_pdt["skipped"]))

            # 5. Catastrophic-Only Stop Protection: a -5% dip on OMNI ETF does NOT trigger tight stop-out!
            acct_held = copy.deepcopy(acct_cash)
            dip_px = round(first_px * 0.95, 2)
            acct_held["positions"] = {
                first_sym: {"symbol": first_sym, "quantity": float(first_qty), "sellable": float(first_qty), "average_cost": first_px, "market_value": first_qty * dip_px}
            }
            acct_held["quotes"] = {**quotes, first_sym: {**quotes[first_sym], "bid": dip_px, "ask": round(dip_px + 0.02, 2), "last": dip_px}}
            ctrl.seed_protection(acct_held)
            marks = ctrl.ledger.get("protection") or {}
            self.assertTrue(marks[first_sym]["is_omni_all_weather"])
            self.assertAlmostEqual(marks[first_sym]["stop"], round(first_px * 0.88, 2), delta=0.05)

    def test_06_live_workspace_control_db_authorizations_match_config_hash(self) -> None:
        live_db = REPO_ROOT / "database" / "control.db"
        if not live_db.is_file():
            self.skipTest("live control.db not present")
        ledger = Ledger(live_db)
        for ver, asset, strat in [
            ("omni_all_weather_v1", "equity", "omni_all_weather_trinity"),
            ("pattern_shape_fast_hard_v1", "equity", "pattern_shape_swing"),
            ("options_breakout_v1", "option", "options_momentum_breakout"),
        ]:
            rec = ledger.model(ver)
            self.assertIsNotNone(rec, f"{ver} not registered in live control.db")
            self.assertEqual(rec.get("status"), "production")
            expected_hash = compute_policy_manifest(self.live_cfg, asset=asset, strategy_id=strat, version=ver)["policy_hash"]
            got_hash = (rec.get("report") or {}).get("policy_hash") or rec.get("policy_hash")
            self.assertEqual(got_hash, expected_hash, f"{ver} policy_hash stale vs live config.json!")

    def test_07_omni_cancelled_zero_fill_buy_retries_and_blocks_duplicates(self) -> None:
        class _StatefulOmniBroker(_FakeOmniBroker):
            schemas = {
                "get_equity_quotes": {},
                "place_equity_order": {},
                "review_equity_order": {},
                "cancel_equity_order": {},
            }

            def __init__(self, quotes: dict[str, dict]):
                super().__init__(quotes)
                self.next_state = "confirmed"
                self.cancelled_ids: list[str] = []

            def call(self, name: str, args: dict):
                if name == "place_equity_order":
                    self.submitted.append(dict(args))
                    oid = f"omni-ord-{len(self.submitted)}"
                    st = self.next_state
                    return {
                        "order": {
                            "id": oid,
                            "ref_id": args.get("ref_id"),
                            "state": st,
                            "symbol": args.get("symbol"),
                            "side": args.get("side"),
                            "quantity": args.get("quantity"),
                            "cumulative_quantity": args.get("quantity") if st == "filled" else "0.00000000",
                            "price": args.get("limit_price"),
                            "created_at": utcnow(),
                            "updated_at": utcnow(),
                        }
                    }
                if name == "cancel_equity_order":
                    oid = str(args.get("order_id") or "")
                    self.cancelled_ids.append(oid)
                    return {
                        "order": {
                            "id": oid,
                            "state": "cancelled",
                            "cumulative_quantity": "0.00000000",
                            "updated_at": utcnow(),
                        }
                    }
                return super().call(name, args)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            panel = _make_panel(280, "crisis")
            _seed_bars_db(root / "database/discovery.db", panel)

            now_iso = utcnow()
            quotes = {}
            for s in OMNI_APEX_SIGNAL_SYMBOLS:
                px = round(float(panel["close"][-1, panel["idx"][s]]), 2)
                quotes[s] = {
                    "symbol": s,
                    "bid": round(px - 0.01, 2),
                    "ask": round(px + 0.01, 2),
                    "last": px,
                    "previous_close": px,
                    "observed_at": now_iso,
                    "received_at": now_iso,
                    "source": "robinhood",
                    "synthetic": False,
                }
            # Keep panel's exact UUP/XLP prices so crisis target weights stay cleanly 60% UUP / 40% XLP
            uup_px = round(float(panel["close"][-1, panel["idx"]["UUP"]]), 2)
            xlp_px = round(float(panel["close"][-1, panel["idx"]["XLP"]]), 2)
            quotes["UUP"]["bid"] = round(uup_px - 0.01, 2)
            quotes["UUP"]["ask"] = round(uup_px + 0.01, 2)
            quotes["UUP"]["last"] = uup_px
            quotes["XLP"]["bid"] = round(xlp_px - 0.01, 2)
            quotes["XLP"]["ask"] = round(xlp_px, 2)
            quotes["XLP"]["last"] = xlp_px

            # Compute exact target allocation from the crisis panel so UUP is already filled and XLP is the sole shortfall
            tgt_check = compute_omni_all_weather_target(REPO_ROOT, config=cfg, panel_override=panel)
            uup_w = float((tgt_check["target_weights"] or {}).get("UUP", 0.60))
            xlp_w = float((tgt_check["target_weights"] or {}).get("XLP", 0.40))
            nav_usd = 1165.63
            uup_held_qty = int((nav_usd * 0.995 * uup_w) // quotes["UUP"]["ask"])
            uup_mv = round(uup_held_qty * uup_px, 2)
            rem_cash = round(nav_usd - uup_mv, 2)
            xlp_exp_qty = int((nav_usd * 0.995 * xlp_w) // quotes["XLP"]["ask"])
            self.assertGreaterEqual(xlp_exp_qty, 2)

            broker = _StatefulOmniBroker(quotes)
            ctrl = Controller(root, broker)
            authorize_policy(
                ctrl.ledger,
                cfg,
                version="omni_all_weather_v1",
                asset="equity",
                strategy_id="omni_all_weather_trinity",
                reference="test-omni-retry",
                status="production",
            )
            # Seed existing held UUP position metadata
            ctrl.ledger.set("omni_all_weather_positions", {
                "UUP": {
                    "symbol": "UUP",
                    "session": "2026-12-11",
                    "entry_price": uup_px,
                    "stop_price": round(uup_px * 0.88, 2),
                    "stop_fraction": 0.12,
                    "ref_id": "uup-held-ref",
                    "order_id": "uup-held-oid",
                }
            })
            ctrl.ledger.set("omni_all_weather_state", {
                "target_weights": dict(tgt_check["target_weights"]),
                "last_rebalance_session": "2026-12-11",
                "regime": "CRISIS_DEF",
                "updated_at": now_iso,
            })

            mon_eod = datetime(2026, 12, 14, 15, 36, tzinfo=NY_TZ)
            sess_eod = {
                "open": True,
                "session": "2026-12-14",
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 366.0,
                "observed_at": mon_eod.astimezone(timezone.utc).isoformat(),
            }
            acct = {
                "account_number": cfg["account_number"],
                "complete": True,
                "source": "robinhood",
                "synthetic": False,
                "equity": nav_usd,
                "cash": rem_cash,
                "buying_power": rem_cash,
                "unsettled_funds": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {
                    "UUP": {"symbol": "UUP", "quantity": float(uup_held_qty), "sellable": float(uup_held_qty), "average_cost": uup_px, "market_value": uup_mv},
                },
                "option_positions": {},
                "option_exposure": {},
                "theme_exposure": {},
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "orders": [],
                "quotes": quotes,
                "observed_at": now_iso,
                "received_at": now_iso,
            }

            # 1. Attempt 0 submits buy XLP, rests confirmed (zero fill)
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props0 = ctrl._screen_entries_impl(acct)
            self.assertEqual(len(props0), 1)
            self.assertEqual(props0[0]["symbol"], "XLP")
            self.assertEqual(props0[0]["attempt"], 0)
            self.assertEqual(props0[0]["result"]["state"], "confirmed")
            oid0 = props0[0]["result"]["order_id"]
            qty0 = int(props0[0]["quantity"])
            px0 = float(props0[0]["limit_price"])
            self.assertIn("XLP", ctrl.ledger.get("omni_all_weather_positions") or {})

            # 2. While order is still open/confirmed at broker, next cycle MUST NOT duplicate!
            open_ord = {
                "id": oid0,
                "ref_id": broker.submitted[0]["ref_id"],
                "symbol": "XLP",
                "side": "buy",
                "state": "confirmed",
                "quantity": str(qty0),
                "cumulative_quantity": "0.00000000",
                "price": f"{px0:.2f}",
                "created_at": (datetime.now(timezone.utc) - timedelta(seconds=55)).isoformat(),
                "updated_at": now_iso,
            }
            acct_open = copy.deepcopy(acct)
            acct_open["buying_power"] = round(rem_cash - qty0 * px0, 2)
            acct_open["orders"] = [open_ord]
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props_dup_guard = ctrl._screen_entries_impl(acct_open)
            self.assertEqual(props_dup_guard, [])
            self.assertEqual(len(broker.submitted), 1)

            # 3. After 55s (>= 45s OMNI TTL), cancel_stale_entry_orders reaps it & purges phantom XLP metadata
            reaped = ctrl.cancel_stale_entry_orders(acct_open)
            self.assertEqual(len(reaped), 1)
            self.assertEqual(reaped[0]["stage"], "omni_eod_stale_expired")
            self.assertTrue(reaped[0]["confirmed_cancelled"])
            om_after_cancel = ctrl.ledger.get("omni_all_weather_positions") or {}
            self.assertNotIn("XLP", om_after_cancel)
            self.assertIn("UUP", om_after_cancel)
            self.assertAlmostEqual(acct_open["buying_power"], rem_cash, places=2)

            # 4. Next cycle: ask ticked up by +$0.02 with a 3-cent spread
            # Retry (:r1) refreshes quote and crosses live ask decisively and FILLS!
            new_ask = round(xlp_px + 0.02, 2)
            quotes["XLP"]["bid"] = round(new_ask - 0.03, 2)
            quotes["XLP"]["ask"] = new_ask
            quotes["XLP"]["last"] = round(new_ask - 0.01, 2)
            broker.next_state = "filled"
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props1 = ctrl._screen_entries_impl(acct_open)
            self.assertEqual(len(props1), 1)
            self.assertEqual(props1[0]["symbol"], "XLP")
            self.assertEqual(props1[0]["attempt"], 1)
            self.assertEqual(props1[0]["limit_price"], new_ask)
            self.assertEqual(props1[0]["result"]["state"], "filled")
            self.assertEqual(len(broker.submitted), 2)
            self.assertNotEqual(broker.submitted[0]["ref_id"], broker.submitted[1]["ref_id"])

            # 5. Even if account['positions'] hasn't refreshed yet, filled :r1 strictly blocks any duplicate!
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props_after_fill = ctrl._screen_entries_impl(acct_open)
            self.assertEqual(props_after_fill, [])
            self.assertEqual(len(broker.submitted), 2)

            # 6. Partially-filled cancelled order in broker_orders must NEVER advance to retry!
            pf_ref, _ = ctrl._resolve_omni_attempt_ref(
                side="buy", version="omni_all_weather_v1", symbol="TLT", sess_date_str="2026-12-14", qty=4, account=acct,
            )
            self.assertIsNotNone(pf_ref)
            with ctrl.ledger.transaction() as c_pf:
                c_pf.execute(
                    "INSERT INTO intents VALUES (?,?,?,?,?,?,?,?)",
                    (pf_ref, json.dumps({"symbol": "TLT", "asset": "equity", "quantity": 4}), "cancelled", "bo-pf-1", 0.0, 0.0, now_iso, now_iso),
                )
            ctrl.ledger.broker_order("equity", {
                "id": "bo-pf-1",
                "ref_id": pf_ref,
                "symbol": "TLT",
                "state": "cancelled",
                "quantity": "4",
                "cumulative_quantity": "2.00000000",
                "executions": [{"id": "ex-pf-1", "quantity": "2", "price": "81.75"}],
                "updated_at": now_iso,
            })
            blocked_ref, _ = ctrl._resolve_omni_attempt_ref(
                side="buy", version="omni_all_weather_v1", symbol="TLT", sess_date_str="2026-12-14", qty=4, account=acct,
            )
            self.assertIsNone(blocked_ref)

    def test_08_omni_stale_sell_reaped_without_touching_non_omni_sells(self) -> None:
        class _SellRetryBroker(_FakeOmniBroker):
            schemas = {
                "get_equity_quotes": {},
                "place_equity_order": {},
                "review_equity_order": {},
                "cancel_equity_order": {},
            }

            def __init__(self, quotes: dict[str, dict]):
                super().__init__(quotes)
                self.next_state = "confirmed"
                self.cancelled_ids: list[str] = []

            def call(self, name: str, args: dict):
                if name == "place_equity_order":
                    self.submitted.append(dict(args))
                    oid = f"omni-sell-{len(self.submitted)}"
                    st = self.next_state
                    return {
                        "order": {
                            "id": oid,
                            "ref_id": args.get("ref_id"),
                            "state": st,
                            "symbol": args.get("symbol"),
                            "side": args.get("side"),
                            "quantity": args.get("quantity"),
                            "cumulative_quantity": args.get("quantity") if st == "filled" else "0.00000000",
                            "price": args.get("limit_price"),
                            "created_at": utcnow(),
                            "updated_at": utcnow(),
                        }
                    }
                if name == "cancel_equity_order":
                    oid = str(args.get("order_id") or "")
                    self.cancelled_ids.append(oid)
                    return {
                        "order": {
                            "id": oid,
                            "state": "cancelled",
                            "cumulative_quantity": "0.00000000",
                            "updated_at": utcnow(),
                        }
                    }
                return super().call(name, args)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            panel = _make_panel(280, "crisis")
            _seed_bars_db(root / "database/discovery.db", panel)

            now_iso = utcnow()
            quotes = {}
            for s in OMNI_APEX_SIGNAL_SYMBOLS:
                px = round(float(panel["close"][-1, panel["idx"][s]]), 2)
                quotes[s] = {
                    "symbol": s, "bid": round(px - 0.01, 2), "ask": round(px + 0.01, 2),
                    "last": px, "previous_close": px, "observed_at": now_iso, "received_at": now_iso,
                    "source": "robinhood", "synthetic": False,
                }
            quotes["FISV"] = {
                "symbol": "FISV", "bid": 49.15, "ask": 49.17, "last": 49.16, "previous_close": 49.00,
                "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False,
            }
            broker = _SellRetryBroker(quotes)
            ctrl = Controller(root, broker)
            authorize_policy(
                ctrl.ledger, cfg, version="omni_all_weather_v1", asset="equity",
                strategy_id="omni_all_weather_trinity", reference="test-omni-sell-retry", status="production",
            )
            mon_eod = datetime(2026, 12, 14, 15, 36, tzinfo=NY_TZ)
            sess_eod = {
                "open": True, "session": "2026-12-14", "market_hours": "regular_hours",
                "is_extended": False, "mins_since_open": 366.0,
                "observed_at": mon_eod.astimezone(timezone.utc).isoformat(),
            }
            acct = {
                "account_number": cfg["account_number"], "complete": True, "source": "robinhood", "synthetic": False,
                "equity": 1165.63, "cash": 280.0, "buying_power": 280.0, "unsettled_funds": 0.0,
                "account_type": "limited_margin", "limited_margin": True, "option_level": "option_level_2",
                "positions": {
                    "FISV": {"symbol": "FISV", "quantity": 18.0, "sellable": 18.0, "average_cost": 49.45, "market_value": 884.70},
                },
                "option_positions": {}, "option_exposure": {}, "theme_exposure": {},
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "orders": [], "quotes": quotes,
                "observed_at": now_iso, "received_at": now_iso,
            }

            # Attempt 0 sells FISV at $49.15, rests confirmed
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props0 = ctrl._screen_entries_impl(acct)
            self.assertEqual(len(props0), 1)
            self.assertEqual(props0[0]["side"], "sell")
            self.assertEqual(props0[0]["symbol"], "FISV")
            self.assertEqual(props0[0]["attempt"], 0)
            oid0 = props0[0]["result"]["order_id"]

            # Put both the resting OMNI sell AND an unrelated manual equity sell in account['orders']
            acct_s = copy.deepcopy(acct)
            acct_s["positions"]["FISV"]["sellable"] = 0.0
            acct_s["orders"] = [
                {
                    "id": oid0,
                    "ref_id": broker.submitted[0]["ref_id"],
                    "symbol": "FISV",
                    "side": "sell",
                    "state": "confirmed",
                    "quantity": "18",
                    "cumulative_quantity": "0.00000000",
                    "price": "49.15",
                    "created_at": (datetime.now(timezone.utc) - timedelta(seconds=50)).isoformat(),
                    "updated_at": now_iso,
                },
                {
                    "id": "manual-sell-keep",
                    "symbol": "AAPL",
                    "side": "sell",
                    "state": "confirmed",
                    "quantity": "2",
                    "cumulative_quantity": "0.00000000",
                    "price": "250.00",
                    "created_at": (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat(),
                    "updated_at": now_iso,
                },
            ]
            reaped = ctrl.cancel_stale_entry_orders(acct_s)
            self.assertEqual(len(reaped), 1)
            self.assertEqual(reaped[0]["order_id"], oid0)
            self.assertEqual(broker.cancelled_ids, [oid0])
            # Manual sell preserved, buying power NOT inflated by sell cancel, sellable shares restored
            self.assertEqual([o["id"] for o in acct_s["orders"]], ["manual-sell-keep"])
            self.assertAlmostEqual(acct_s["buying_power"], 280.0, places=2)
            self.assertAlmostEqual(acct_s["positions"]["FISV"]["sellable"], 18.0, places=2)

            # Next cycle: bid moved to $49.12 -> retry :r1 refreshes quote and sells cleanly at $49.12!
            quotes["FISV"]["bid"] = 49.12
            quotes["FISV"]["ask"] = 49.14
            broker.next_state = "filled"
            with patch("trading_control.service.market_session", return_value=sess_eod):
                props1 = ctrl._screen_entries_impl(acct_s)
            self.assertEqual(len(props1), 1)
            self.assertEqual(props1[0]["side"], "sell")
            self.assertEqual(props1[0]["symbol"], "FISV")
            self.assertEqual(props1[0]["attempt"], 1)
            self.assertEqual(props1[0]["limit_price"], 49.12)
            self.assertEqual(props1[0]["result"]["state"], "filled")

    def test_09_omni_sell_only_rebalance_updates_state_and_self_heals(self) -> None:
        """Sell-only rebalances (e.g. exiting TMF/XLP while UUP is single-slot capped) must advance
        omni_all_weather_state so future L1 drift compares against the new active target, NOT stale weights.
        Also verifies unfunded buys prevent premature state advancement, and already-converged portfolios self-heal."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            panel = _make_panel(280, "crisis")
            _seed_bars_db(root / "database/discovery.db", panel)

            now_iso = utcnow()
            quotes = {}
            for s in OMNI_APEX_SIGNAL_SYMBOLS:
                px = round(float(panel["close"][-1, panel["idx"][s]]), 2)
                quotes[s] = {
                    "symbol": s, "bid": round(px - 0.01, 2), "ask": round(px + 0.01, 2),
                    "last": px, "previous_close": px, "observed_at": now_iso, "received_at": now_iso,
                    "source": "robinhood", "synthetic": False,
                }
            quotes["UUP"] = {
                "symbol": "UUP", "bid": 30.33, "ask": 30.35, "last": 30.34, "previous_close": 30.34,
                "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False,
            }
            quotes["XLP"] = {
                "symbol": "XLP", "bid": 87.97, "ask": 88.01, "last": 87.99, "previous_close": 87.99,
                "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False,
            }

            broker = _FakeOmniBroker(quotes)
            ctrl = Controller(root, broker)
            authorize_policy(
                ctrl.ledger, cfg, version="omni_all_weather_v1", asset="equity",
                strategy_id="omni_all_weather_trinity", reference="test-omni-sell-only", status="production",
            )
            # Seed stale 2026-12-14 target weights {UUP: 0.6, XLP: 0.125, TMF: 0.275}
            ctrl.ledger.set("omni_all_weather_state", {
                "target_weights": {"UUP": 0.6, "XLP": 0.125, "TMF": 0.275},
                "last_rebalance_session": "2026-12-14",
                "regime": "CRISIS_DEF",
                "updated_at": now_iso,
            })
            ctrl.ledger.set("omni_all_weather_positions", {
                "UUP": {"symbol": "UUP", "session": "2026-12-11", "entry_price": 30.18, "stop_price": 26.56, "stop_fraction": 0.12},
                "XLP": {"symbol": "XLP", "session": "2026-12-14", "entry_price": 89.06, "stop_price": 78.37, "stop_fraction": 0.12},
            })

            thu_eod = datetime(2026, 12, 17, 15, 36, tzinfo=NY_TZ)
            sess_eod = {
                "open": True, "session": "2026-12-17", "market_hours": "regular_hours",
                "is_extended": False, "mins_since_open": 366.0,
                "observed_at": thu_eod.astimezone(timezone.utc).isoformat(),
            }
            # Mock OMNI target shifting to {UUP: 0.7475} (capped at 0.65 -> desired 24 shs; held 23 shs -> $30.35 < $80 min_trade)
            fake_target = {
                "model": "omni_all_weather_v1",
                "as_of_date": "2026-12-17",
                "observed_at": now_iso,
                "regime": "CRISIS_DEF",
                "canaries_green": 1,
                "target_weights": {"UUP": 0.7475},
                "raw_target_weights": {"UUP": 0.7475},
                "cash_weight": 0.2525,
                "rebalance_triggered": True,
                "l1_drift": 0.5475,
            }
            # 1. Final sell-only leg (SELL 1 XLP) fills -> immediately advances omni_all_weather_state!
            acct = {
                "account_number": cfg["account_number"], "complete": True, "source": "robinhood", "synthetic": False,
                "equity": 1150.17, "cash": 364.14, "buying_power": 364.14, "unsettled_funds": 287.05,
                "account_type": "limited_margin", "limited_margin": True, "option_level": "option_level_2",
                "positions": {
                    "UUP": {"symbol": "UUP", "quantity": 23.0, "sellable": 23.0, "average_cost": 30.18, "market_value": 698.05},
                    "XLP": {"symbol": "XLP", "quantity": 1.0, "sellable": 1.0, "average_cost": 89.06, "market_value": 87.98},
                },
                "option_positions": {}, "option_exposure": {}, "theme_exposure": {},
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "orders": [], "quotes": quotes,
                "observed_at": now_iso, "received_at": now_iso,
            }
            with patch("trading_control.service.market_session", return_value=sess_eod), \
                 patch("trading_control.omni_all_weather_engine.compute_omni_all_weather_target", return_value=fake_target):
                props = ctrl._screen_entries_impl(acct)
            self.assertEqual(len(props), 1)
            self.assertEqual(props[0]["side"], "sell")
            self.assertEqual(props[0]["symbol"], "XLP")
            self.assertEqual(props[0]["result"]["state"], "filled")
            st_after = ctrl.ledger.get("omni_all_weather_state") or {}
            self.assertEqual(st_after.get("target_weights"), {"UUP": 0.7475})
            self.assertEqual(st_after.get("last_rebalance_session"), "2026-12-17")

            # 2. Already-converged portfolio (UUP 23 shs only) with stale omni_all_weather_state self-heals cleanly!
            ctrl.ledger.set("omni_all_weather_state", {
                "target_weights": {"UUP": 0.6, "XLP": 0.125, "TMF": 0.275},
                "last_rebalance_session": "2026-12-14",
                "regime": "CRISIS_DEF",
                "updated_at": now_iso,
            })
            acct_conv = copy.deepcopy(acct)
            acct_conv["positions"].pop("XLP")
            acct_conv["cash"] = 452.12
            acct_conv["buying_power"] = 452.12
            with patch("trading_control.service.market_session", return_value=sess_eod), \
                 patch("trading_control.omni_all_weather_engine.compute_omni_all_weather_target", return_value=fake_target):
                props_conv = ctrl._screen_entries_impl(acct_conv)
            self.assertEqual(props_conv, [])
            st_healed = ctrl.ledger.get("omni_all_weather_state") or {}
            self.assertEqual(st_healed.get("target_weights"), {"UUP": 0.7475})
            self.assertEqual(st_healed.get("last_rebalance_session"), "2026-12-17")

            # 3. Unfunded buy shortfall MUST NOT prematurely advance omni_all_weather_state!
            plan_unfunded = plan_omni_rebalance_orders(
                {"UUP": 0.65, "XLP": 0.25},
                equity=1150.17,
                avail_cash=10.0,
                positions={"UUP": {"symbol": "UUP", "quantity": 23.0, "sellable": 23.0}},
                quotes=quotes,
                min_trade_usd=80.0,
                max_single_slot_frac=0.65,
            )
            self.assertEqual(plan_unfunded["buys"], [])
            self.assertEqual(len(plan_unfunded["unfunded_buys"]), 1)
            self.assertEqual(plan_unfunded["unfunded_buys"][0]["symbol"], "XLP")

    def test_10_uup_low_beta_defensive_recirculates_in_bull_expansion_only(self) -> None:
        from trading_control.equity_sim_tracker import LOW_BETA_DEFENSIVE_SYMBOLS, evaluate_held_equity_sim_vs_reality

        self.assertIn("UUP", LOW_BETA_DEFENSIVE_SYMBOLS)
        self.assertIn("SHY", LOW_BETA_DEFENSIVE_SYMBOLS)
        self.assertIn("TLT", LOW_BETA_DEFENSIVE_SYMBOLS)

        # 1) evaluate_held_equity_sim_vs_reality must NOT shield UUP from recirculation during BULL_EXPANSION
        sim_bull = evaluate_held_equity_sim_vs_reality(
            symbol="UUP",
            quantity=23.0,
            entry_cost=30.18,
            bid=30.49,
            ask=30.50,
            stop_price=26.56,
            target_price=31.50,
            peak_price=30.50,
            vol20=0.004,
            live_nlp_score=0.0,
            fp_drift=0.02,
            macro_regime="BULL_EXPANSION",
        )
        self.assertFalse(bool(sim_bull["protect_from_recirc_trim"]))

        # 2) Controller recirculation trims OMNI UUP in BULL_EXPANSION (p_bull=0.92), blocks in BEAR_DEFENSIVE,
        #    and strictly respects the <$25k same-day PDT buy shield!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _seed_bars_db(root / "database/discovery.db", _make_panel(280, "bull"))

            now_iso = utcnow()
            quotes = {
                "UUP": {
                    "symbol": "UUP", "bid": 30.49, "ask": 30.50, "last": 30.49, "previous_close": 30.45,
                    "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False,
                },
                "NVDA": {
                    "symbol": "NVDA", "bid": 140.00, "ask": 140.05, "last": 140.02, "previous_close": 137.00,
                    "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False,
                },
            }
            broker = _FakeOmniBroker(quotes)
            ctrl = Controller(root, broker)
            ctrl.ledger.set("omni_all_weather_positions", {
                "UUP": {"symbol": "UUP", "session": "2026-12-14", "entry_price": 30.18, "stop_price": 26.56}
            })
            ctrl.ledger.set("protection", {
                "UUP": {
                    "position_id": "uup-1", "high": 30.50, "stop": 26.56, "target": 32.00,
                    "is_omni_all_weather": True, "source": "omni_all_weather_trinity",
                    "protect_from_recirc_trim": True, "gittins_bps_per_hr": 3.95,
                }
            })
            ctrl.ledger.set("held_equity_sim_monitor", {
                "observed_at": now_iso,
                "equities": {"UUP": {"protect_from_recirc_trim": True, "gittins_bps_per_hr": 3.95}},
            })
            sess = {
                "open": True, "session": "2026-12-18", "market_hours": "regular_hours",
                "is_extended": False, "mins_since_open": 120.0, "observed_at": now_iso,
            }
            acct = {
                "account_number": cfg["account_number"], "complete": True, "source": "robinhood", "synthetic": False,
                "equity": 1153.39, "cash": 452.12, "buying_power": 452.12, "unsettled_funds": 0.0,
                "unsettled_pending_bp_credit": 0.0, "account_type": "limited_margin", "limited_margin": True,
                "option_level": "option_level_2", "enable_gittins_rotation": True,
                "positions": {
                    "UUP": {"symbol": "UUP", "quantity": 23.0, "sellable": 23.0, "average_cost": 30.18, "market_value": 701.27},
                },
                "option_positions": {}, "option_exposure": {}, "theme_exposure": {},
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "orders": [], "quotes": quotes,
                "observed_at": now_iso, "received_at": now_iso,
            }

            # (a) BEAR_DEFENSIVE -> UUP MUST remain protected!
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "p_bull": 0.10})
            res_bear = ctrl._propose_recirculation_trim(
                acct, 220.0, "NVDA", 0.85, sess, "regular_hours", False, for_option=True, dynamic_scale=1.2,
            )
            self.assertIsNone(res_bear)
            self.assertEqual(broker.submitted, [])

            # (b) BULL_EXPANSION with same-day buy on UUP -> FINRA PDT shield MUST still block!
            ctrl.ledger.set("macro_regime", {"regime": "BULL_EXPANSION", "is_bearish": False, "p_bull": 0.92})
            acct_t0 = copy.deepcopy(acct)
            acct_t0["orders"] = [{
                "symbol": "UUP", "side": "buy", "state": "filled", "quantity": "23",
                "cumulative_quantity": "23", "created_at": "2026-12-18T14:35:00+00:00",
            }]
            res_t0 = ctrl._propose_recirculation_trim(
                acct_t0, 220.0, "NVDA", 0.85, sess, "regular_hours", False, for_option=True, dynamic_scale=1.2,
            )
            self.assertIsNone(res_t0)
            self.assertEqual(broker.submitted, [])

            # (c) BULL_EXPANSION (p_bull=0.92) with overnight UUP -> cleanly trims UUP to fund option!
            res_bull = ctrl._propose_recirculation_trim(
                acct, 220.0, "NVDA", 0.85, sess, "regular_hours", False, for_option=True, dynamic_scale=1.2,
            )
            self.assertIsNotNone(res_bull)
            self.assertEqual(res_bull["symbol"], "UUP")
            self.assertEqual(res_bull["result"]["state"], "filled")
            self.assertGreaterEqual(int(res_bull["trim_qty"]), 7)

    def test_11_tactical_equity_exempt_from_omni_eod_and_sub2k_instant_bp(self) -> None:
        from trading_control.types import OrderIntent

        now_iso = utcnow()
        quotes = {
            "UUP": {"symbol": "UUP", "bid": 30.49, "ask": 30.50, "last": 30.49, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
            "NVDA": {"symbol": "NVDA", "bid": 140.00, "ask": 140.05, "last": 140.02, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
            "FISV": {"symbol": "FISV", "bid": 49.15, "ask": 49.19, "last": 49.17, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
        }
        # 1) OMNI EOD rebalance exempts active tactical sleeve (NVDA) while still rotating unexempt legacy FISV!
        plan = plan_omni_rebalance_orders(
            {"UUP": 0.65},
            equity=1153.39,
            avail_cash=150.0,
            positions={
                "UUP": {"symbol": "UUP", "quantity": 20.0, "sellable": 20.0, "average_cost": 30.18, "market_value": 609.80},
                "NVDA": {"symbol": "NVDA", "quantity": 2.0, "sellable": 2.0, "average_cost": 138.00, "market_value": 280.00},
                "FISV": {"symbol": "FISV", "quantity": 2.0, "sellable": 2.0, "average_cost": 49.50, "market_value": 98.30},
            },
            quotes=quotes,
            exempt_symbols={"NVDA"},
            rotate_legacy_equities=True,
        )
        sell_syms = [s["symbol"] for s in plan["sells"]]
        self.assertIn("FISV", sell_syms)
        self.assertNotIn("NVDA", sell_syms)
        self.assertTrue(any(sk["symbol"] == "NVDA" and sk["reason"] == "tactical_sleeve_exempt" for sk in plan["skipped"]))

        # 2) RiskManager allows sub-$2k tactical swing with instant/uncleared BP when enabled,
        #    while still rejecting when flag is disabled and still rejecting margin borrowing!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _seed_bars_db(root / "database/discovery.db", _make_panel(280, "bull"))

            broker = _FakeOmniBroker(quotes)
            ctrl = Controller(root, broker)
            ctrl.ledger.register_model("hs_test_v1", "production", {"walk_forward_mean": 0.02, "walk_forward_signals": 50})
            intent = OrderIntent(
                "ref-hs-sub2k-1", cfg["account_number"], "equity", "NVDA", "buy", 2, 140.05, "open",
                "high_score_equity_intraday", "hs_test_v1", theme="ai_semiconductors",
                expected_net_profit=6.5, stop_price=137.00, planned_loss=6.10,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=quotes["NVDA"], market_hours="regular_hours",
            )
            # Account with $150 settled cash + $300 unsettled instant proceeds = $450 BP (zero margin!)
            acct_inst = {
                "account_number": cfg["account_number"], "complete": True, "source": "robinhood", "synthetic": False,
                "equity": 1153.39, "cash": 150.00, "unsettled_funds": 300.00, "buying_power": 450.00,
                "account_type": "limited_margin", "limited_margin": True, "market_regime": "BULL_EXPANSION",
                "planned_risk": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "theme_exposure": {}, "option_exposure": {}, "quotes": quotes,
                "observed_at": now_iso, "received_at": now_iso,
            }
            dec_ok = ctrl.executor.risk.evaluate(intent, acct_inst)
            self.assertTrue(dec_ok.allowed, f"Expected sub-$2k instant-BP swing allowed, got: {dec_ok.reason}")

            # Disabled sub2k flag -> still enforces FINRA 4210 $2,000 floor!
            cfg_strict = copy.deepcopy(cfg)
            cfg_strict["high_score_equity_allow_sub2k_swing"] = False
            ctrl.executor.risk.reload_config(cfg_strict)
            dec_strict = ctrl.executor.risk.evaluate(intent, acct_inst)
            self.assertFalse(dec_strict.allowed)
            self.assertIn("FINRA 4210", dec_strict.reason)


if __name__ == "__main__":
    unittest.main()
