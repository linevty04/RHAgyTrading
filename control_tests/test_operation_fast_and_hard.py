"""
Operation Fast and Hard — End-to-End Regression & Production Replay Verification Suite.
Tests:
  1. Live config.json validation ($0 cash floor, removed quantity caps, pattern_shape parameters, FINRA 4210 intact).
  2. Strictly causal pattern_shape_engine (Systemic Flush gate, DOUBLE_FLUSH / HB_SPRING / CLEAN_SPRING /
     BULL_ENGULF / BEAR_DEADCAT_PUT, morning carryover anti-chase guard, option drift overlay).
  3. Production Controller replay on $1,182.29 ($0 floor): 2-slot ~98% full-cash deployment, Step-Floor Runner
     (+2.5%->+0.8%, +5.5%->+3.0%, +9.0%->+5.5%, +12.5%->+8.5%), T+3 max-hold EOD exit, AND universal FINRA 4210
     PDT exit protection (blocks T+0 discretionary equity sell at $1,182.29, permits T+1+ exit).
  4. risk.py:1254 hard_opt_loss NameError fix + portfolio_greeks.py Apex cap + $500 option admission on $1,182.29.
  5. options_worker.py Systemic-Flush Call countertrend override (admits flush spring call, still blocks non-flush knife).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zoneinfo

from trading_control.cli import authorize_policy
from trading_control.ledger import Ledger
from trading_control.options_worker import eval_option_eligibility
from trading_control.pattern_shape_engine import (
    compute_market_flush_context,
    compute_pattern_shape_option_overlay,
    evaluate_symbol_pattern_shapes,
    scan_pattern_shape_signals,
)
from trading_control.portfolio_greeks import PortfolioGreekEngine
from trading_control.risk import RiskManager
from trading_control.service import Controller
from trading_control.types import (
    OrderIntent,
    compute_policy_manifest,
    utcnow,
    validate_control_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_CFG_PATH = REPO_ROOT / "trading_control" / "config.json"


def _make_synthetic_bars(
    n: int = 140,
    start_px: float = 100.0,
    daily_vol: float = 0.018,
    vol_base: float = 1_500_000.0,
    tail_override=None,
):
    """Creates strictly causal synthetic daily OHLCV bars for deterministic pattern testing."""
    bars = []
    px = float(start_px)
    d0 = datetime(2026, 4, 1, tzinfo=timezone.utc)
    for k in range(n):
        dt_str = (d0 + timedelta(days=k)).strftime("%Y-%m-%d")
        # Mild deterministic oscillation around start_px
        chg = daily_vol * (1.0 if (k % 2 == 0) else -0.95) * 0.45
        o = px
        c = round(max(10.0, o * (1.0 + chg)), 4)
        h = round(max(o, c) * 1.008, 4)
        l = round(min(o, c) * 0.992, 4)
        v = vol_base
        bars.append((dt_str, o, h, l, c, v))
        px = c
    if tail_override:
        for rel_idx, tup in tail_override:
            idx = n + rel_idx
            bars[idx] = (bars[idx][0], *tup)
    return bars


def _seed_discovery_db(db_path: Path, bars_by_sym: dict[str, list[tuple]]):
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
        for sym, rows in bars_by_sym.items():
            for dt_s, o, h, l, c, v in rows:
                conn.execute(
                    "INSERT INTO bars (symbol, as_of, open, high, low, close, volume) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (sym, f"{dt_s}T21:00:00+00:00", o, h, l, c, v),
                )
    conn.close()


class _FakeBroker:
    schemas = {"get_equity_quotes": {}, "place_equity_order": {}, "review_equity_order": {}}

    def __init__(self, quotes: dict[str, dict]):
        self._quotes = quotes
        self.submitted = []

    def call(self, name: str, args: dict):
        if name == "get_equity_quotes":
            syms = args.get("symbols") or []
            out = []
            for s in syms:
                q = self._quotes.get(s)
                if q:
                    out.append({
                        "quote": {
                            "symbol": s,
                            "state": "active",
                            "has_traded": True,
                            "bid_price": q["bid"],
                            "ask_price": q["ask"],
                            "last_trade_price": q.get("last_trade_price", q["bid"]),
                            "venue_bid_time": q["observed_at"],
                            "venue_ask_time": q["observed_at"],
                            "previous_close": q.get("previous_close"),
                            "open_price": q.get("open"),
                            "high_price": q.get("high"),
                            "low_price": q.get("low"),
                            "volume": q.get("volume"),
                        }
                    })
            return {"results": out}
        if name == "review_equity_order":
            return {"order_checks": {}}
        if name == "place_equity_order":
            self.submitted.append(dict(args))
            return {
                "order": {
                    "id": f"ord-{len(self.submitted)}",
                    "state": "filled",
                    "symbol": args.get("symbol"),
                    "side": args.get("side"),
                    "quantity": args.get("quantity"),
                    "price": args.get("price"),
                }
            }
        return {}


class TestOperationFastAndHard(unittest.TestCase):
    def setUp(self) -> None:
        self.live_cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))

    def test_01_live_config_operation_fast_and_hard_invariants(self) -> None:
        validate_control_config(self.live_cfg, require_core_keys=True)
        # Cash floors & reserves cleanly removed to $0.00
        self.assertEqual(float(self.live_cfg["cash_floor_usd"]), 0.0)
        self.assertEqual(float(self.live_cfg["hard_cash_floor_usd"]), 0.0)
        self.assertEqual(float(self.live_cfg["cash_floor_nav_fraction"]), 0.0)
        self.assertEqual(float(self.live_cfg["hard_cash_floor_nav_fraction"]), 0.0)
        self.assertEqual(float(self.live_cfg["options_continuation_padding_usd"]), 0.0)
        self.assertEqual(float(self.live_cfg["cash_reserve_fraction"]), 0.0)
        self.assertEqual(float(self.live_cfg["dry_powder_reserve_fraction"]), 0.0)
        # Artificial quantity / risk ceilings expanded
        self.assertGreaterEqual(int(self.live_cfg["cvar_kelly_max_contracts"]), 50)
        self.assertGreaterEqual(int(self.live_cfg["max_positions"]), 100)
        self.assertGreaterEqual(float(self.live_cfg["hard_options_loss_ceiling"]), 0.95)
        self.assertGreaterEqual(float(self.live_cfg["option_risk_max_fraction"]), 0.45)
        self.assertGreaterEqual(float(self.live_cfg["apex_option_risk_max_fraction"]), 0.60)
        # Operation Fast & Hard pattern autonomy active & unwind disabled
        self.assertTrue(bool(self.live_cfg["pattern_shape_autonomy_enabled"]))
        self.assertEqual(str(self.live_cfg["equity_unwind_mode"]).lower(), "disabled")
        self.assertFalse(bool(self.live_cfg["premarket_equity_entries_enabled"]))
        # FINRA Rule 4210 minimum equity floor stays strictly $2,000
        self.assertEqual(float(self.live_cfg["intraday_margin_min_equity_usd"]), 2000.0)
        # Every options_core_universe symbol is mapped in themes
        themes = self.live_cfg.get("themes") or {}
        for sym in self.live_cfg["options_core_universe"]:
            self.assertIn(sym, themes, f"{sym} missing from config.json['themes']")

    def test_02_pattern_shape_systemic_flush_gate_and_overlays(self) -> None:
        # Build SPY calm vs SPY systemic flush
        spy_calm = _make_synthetic_bars(140, start_px=580.0, daily_vol=0.008)
        qqq_calm = _make_synthetic_bars(140, start_px=500.0, daily_vol=0.010)
        spy_flush = list(spy_calm)
        spy_flush[-1] = (spy_flush[-1][0], 580.0, 581.0, 569.0, 570.0, 80_000_000.0)  # ~-1.7% flush
        qqq_flush = list(qqq_calm)
        qqq_flush[-1] = (qqq_flush[-1][0], 500.0, 501.0, 485.0, 486.0, 60_000_000.0)  # ~-2.8% flush

        # Build a DOUBLE_FLUSH candidate stock (2 consecutive -5% closes near low on 2.0x volume)
        stock_df = _make_synthetic_bars(
            140,
            start_px=50.0,
            daily_vol=0.025,
            vol_base=1_000_000.0,
            tail_override=[
                (-3, (50.0, 50.5, 49.5, 50.0, 1_000_000.0)),
                (-2, (49.8, 50.0, 47.0, 47.2, 1_800_000.0)),  # -5.6%, CLV=0.067
                (-1, (47.0, 47.3, 44.2, 44.4, 2_200_000.0)),  # -5.9%, CLV=0.065, vr=2.2x
            ],
        )

        # Idiosyncratic calm day -> CAP_SPRING MUST NOT FIRE (blocks losing idiosyncratic traps!)
        ctx_calm = compute_market_flush_context(spy_calm, qqq_calm)
        self.assertFalse(ctx_calm["is_moderate_flush"])
        self.assertIsNone(evaluate_symbol_pattern_shapes("TEST", stock_df, ctx_calm))

        # Systemic Flush day -> DOUBLE_FLUSH MUST FIRE!
        ctx_flush = compute_market_flush_context(spy_flush, qqq_flush)
        self.assertTrue(ctx_flush["is_moderate_flush"])
        self.assertTrue(ctx_flush["is_deep_flush"])
        sig_df = evaluate_symbol_pattern_shapes("TEST", stock_df, ctx_flush)
        self.assertIsNotNone(sig_df)
        self.assertEqual(sig_df["pattern_kind"], "DOUBLE_FLUSH")
        self.assertEqual(sig_df["family"], "CAP_SPRING")
        self.assertGreater(sig_df["score"], 2.0)

        # Option overlay gives positive drift boost & countertrend override for CALL, NOT for PUT
        ov_call = compute_pattern_shape_option_overlay(sig_df, "call")
        ov_put = compute_pattern_shape_option_overlay(sig_df, "put")
        self.assertTrue(ov_call["aligned"])
        self.assertTrue(ov_call["allow_countertrend_override"])
        self.assertGreaterEqual(ov_call["mu_boost"], 0.24)
        self.assertFalse(ov_put["aligned"])
        self.assertEqual(ov_put["mu_boost"], 0.0)

        # Calm-day Bullish Engulfing reversal MUST FIRE
        stock_eng = _make_synthetic_bars(
            140,
            start_px=60.0,
            daily_vol=0.020,
            vol_base=1_000_000.0,
            tail_override=[
                (-6, (60.0, 60.5, 59.5, 60.0, 1_000_000.0)),
                (-5, (59.5, 59.8, 58.2, 58.5, 1_000_000.0)),
                (-4, (58.4, 58.6, 57.4, 57.6, 1_000_000.0)),
                (-3, (57.5, 57.8, 56.8, 57.0, 1_000_000.0)),
                (-2, (57.2, 57.4, 55.8, 56.0, 1_100_000.0)),  # red body, r5_prev = -6.7%
                (-1, (55.9, 58.4, 55.7, 58.2, 1_600_000.0)),  # green engulfing O<=prev_C, C>prev_O, clv=0.93, vr=1.6x
            ],
        )
        sig_eng = evaluate_symbol_pattern_shapes("ENGX", stock_eng, ctx_calm)
        self.assertIsNotNone(sig_eng)
        self.assertEqual(sig_eng["pattern_kind"], "BULL_ENGULF")
        self.assertEqual(sig_eng["family"], "BULL_ENGULF")

    def test_03_risk_manager_apex_bugfix_and_full_cash_option_admission_at_1182(self) -> None:
        """Verifies risk.py:1254 hard_opt NameError fix & $500 ITM Call admission at $1,182.29 NAV ($0 floor)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            _seed_discovery_db(root / "database/discovery.db", {})
            ledger = Ledger(root / "database/control.db")
            cfg = dict(self.live_cfg)
            authorize_policy(
                ledger,
                cfg,
                version="options_breakout_v1",
                asset="option",
                strategy_id="options_momentum_breakout",
                reference="test-fast-hard",
                status="production",
            )
            rm = RiskManager(cfg, ledger)
            now_iso = utcnow()
            # 1 contract @ $5.00 = $500 outlay (42.3% of $1,182.29 NAV!) with is_apex_aligned=True
            quote = {
                "symbol": "MSTR",
                "bid": 4.90,
                "ask": 5.00,
                "observed_at": now_iso,
                "received_at": now_iso,
                "source": "robinhood",
                "synthetic": False,
                "dte": 28,
                "delta": 0.62,
                "gamma": 0.04,
                "theta": -0.18,
                "iv": 0.65,
                "spot": 64.40,
                "strike_price": 62.0,
                "option_type": "call",
                "policy_hash": compute_policy_manifest(
                    cfg, asset="option", strategy_id="options_momentum_breakout", version="options_breakout_v1"
                )["policy_hash"],
            }
            intent = OrderIntent(
                ref_id="opt-fast-hard-1",
                account_number=cfg["account_number"],
                asset="option",
                symbol="MSTR",
                side="buy",
                quantity=1,
                limit_price=5.00,
                effect="open",
                strategy_id="options_momentum_breakout",
                model_version="options_breakout_v1",
                theme="crypto_miners_beta",
                expected_net_profit=65.0,
                planned_loss=500.0,
                maximum_loss=500.0,
                direction="debit",
                legs=({
                    "option_id": "mstr-c-62-28d",
                    "option_contract_id": "mstr-c-62-28d",
                    "side": "buy",
                    "position_effect": "open",
                    "ratio_quantity": 1,
                    "option_type": "call",
                    "strike_price": 62.0,
                    "expiration_date": (datetime.now(timezone.utc) + timedelta(days=28)).strftime("%Y-%m-%d"),
                },),
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=quote,
            )
            account = {
                "account_number": cfg["account_number"],
                "complete": True,
                "source": "robinhood",
                "synthetic": False,
                "equity": 1182.29,
                "cash": 1182.29,
                "buying_power": 1182.29,
                "unsettled_funds": 1181.57,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {},
                "option_positions": {},
                "option_exposure": {},
                "theme_exposure": {},
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "options_centric_mode": True,
                "is_apex_aligned": True,
                "apex_option_risk_fraction": 0.60,
                "dynamic_option_risk_fraction": 0.45,
                "dynamic_options_loss_fraction": 0.98,
                "dynamic_aggregate_risk_fraction": 1.0,
                "market_regime": "BULL",
                "observed_at": now_iso,
                "received_at": now_iso,
            }
            dec = rm.evaluate(intent, account)
            self.assertTrue(dec.allowed, f"Expected full-cash option admission at $1,182.29; got: {dec.reason} ({dec.binding_constraint})")
            self.assertEqual(dec.effective_limits["effective_hard_cash_floor_usd"], 0.0)

            # Also verify PortfolioGreekEngine respects configured apex_option_risk_max_fraction (> 0.14)
            pge = PortfolioGreekEngine(cfg)
            greeks = pge.calculate_portfolio_greeks(account)
            ok_g, rsn_g, q_g = pge.evaluate_greek_admission(greeks, intent, account, regime="BULL")
            self.assertTrue(ok_g, f"Expected PortfolioGreekEngine admission; got: {rsn_g}")
            self.assertEqual(q_g, 1)

    def test_04_controller_e2e_replay_full_cash_entries_step_runner_and_pdt_guard(self) -> None:
        """Full production Controller replay at $1,182.29: 2-slot ~98% cash deploy, Step-Floor Runner, T+3 exit, PDT guard."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = dict(self.live_cfg)
            cfg["options_trading_enabled"] = False  # isolate pattern_shape_swing equity replay
            cfg["omni_all_weather_enabled"] = False
            cfg["pattern_shape_require_above_sma200"] = False
            cfg["pattern_shape_max_single_slot_nav_fraction"] = 0.98
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            # Seed SPY/QQQ + PATH/MSTR completed daily bars up to Friday 2026-12-04 (so Monday 2026-12-07 15:40 ET
            # live quote forms Day 2 of DOUBLE_FLUSH during a live Systemic Market Flush!)
            def _make_bars_ending(end_dt: datetime, n: int, start_px: float, daily_vol: float, vol_base: float, tail_override=None):
                bs = _make_synthetic_bars(n, start_px=start_px, daily_vol=daily_vol, vol_base=vol_base, tail_override=tail_override)
                out_b = []
                for idx, row in enumerate(bs):
                    d_s = (end_dt - timedelta(days=(n - 1 - idx))).strftime("%Y-%m-%d")
                    out_b.append((d_s, row[1], row[2], row[3], row[4], row[5]))
                return out_b

            fri_dt = datetime(2026, 12, 4, tzinfo=timezone.utc)
            spy_b = _make_bars_ending(fri_dt, 140, 580.0, 0.008, 70_000_000.0, [(-1, (580.0, 581.0, 579.0, 580.0, 70_000_000.0))])
            qqq_b = _make_bars_ending(fri_dt, 140, 500.0, 0.010, 55_000_000.0, [(-1, (500.0, 501.0, 499.0, 500.0, 55_000_000.0))])
            path_b = _make_bars_ending(
                fri_dt, 140, 12.5, 0.030, 4_000_000.0,
                tail_override=[
                    (-2, (12.0, 12.2, 11.8, 12.0, 4_000_000.0)),
                    (-1, (11.9, 12.0, 11.2, 11.25, 7_000_000.0)),  # Friday red flush day 1 (-6.25%, CLV=0.06)
                ],
            )
            mstr_b = _make_bars_ending(
                fri_dt, 140, 75.0, 0.035, 3_000_000.0,
                tail_override=[
                    (-2, (74.0, 75.0, 73.5, 74.0, 3_000_000.0)),
                    (-1, (73.5, 74.0, 69.5, 69.8, 5_500_000.0)),   # Friday red flush day 1 (-5.68%, CLV=0.07)
                ],
            )
            _seed_discovery_db(
                root / "database/discovery.db",
                {"SPY": spy_b, "QQQ": qqq_b, "PATH": path_b, "MSTR": mstr_b},
            )

            now_iso = utcnow()
            quotes = {
                "SPY": {"bid": 569.95, "ask": 570.05, "last_trade_price": 570.00, "open": 579.5, "high": 580.0, "low": 569.5, "previous_close": 580.0, "volume": 90_000_000, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "QQQ": {"bid": 485.95, "ask": 486.05, "last_trade_price": 486.00, "open": 499.0, "high": 500.0, "low": 485.5, "previous_close": 500.0, "volume": 70_000_000, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "PATH": {"bid": 10.43, "ask": 10.45, "last_trade_price": 10.44, "open": 11.20, "high": 11.30, "low": 10.40, "previous_close": 11.25, "volume": 9_500_000, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "MSTR": {"bid": 64.38, "ask": 64.42, "last_trade_price": 64.40, "open": 69.50, "high": 70.00, "low": 64.20, "previous_close": 69.80, "volume": 7_500_000, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
            }
            broker = _FakeBroker(quotes)
            ctrl = Controller(root, broker)
            authorize_policy(
                ctrl.ledger,
                cfg,
                version="pattern_shape_fast_hard_v1",
                asset="equity",
                strategy_id="pattern_shape_swing",
                reference="test-e2e-replay",
                status="production",
            )

            # Simulate late-day 15:40 ET on Monday Dec 7, 2026
            et_dt = datetime(2026, 12, 7, 15, 40, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
            sess_mon = {
                "open": True,
                "session": "2026-12-07",
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 370.0,
                "observed_at": et_dt.astimezone(timezone.utc).isoformat(),
            }
            acct_mon = {
                "account_number": cfg["account_number"],
                "complete": True,
                "source": "robinhood",
                "synthetic": False,
                "equity": 1182.29,
                "cash": 1182.29,
                "buying_power": 1182.29,
                "unsettled_funds": 1181.57,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {},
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

            with patch("trading_control.service.market_session", return_value=sess_mon):
                props = ctrl._screen_entries_impl(acct_mon)

            filled = [p for p in props if p.get("strategy") == "pattern_shape_swing" and p.get("result", {}).get("state") == "filled"]
            self.assertEqual(len(filled), 2, f"Expected 2 full-cash pattern_shape slots; got {props}")
            total_deployed = sum(p["quantity"] * p["limit_price"] for p in filled)
            # Full expendable cash deployed (> $1,050 out of $1,182.29, completely past old $1,000 floor!)
            self.assertGreater(total_deployed, 1050.0)
            self.assertLessEqual(total_deployed, 1182.29)

            # Now test Step-Floor Runner + FINRA 4210 PDT Exit Guard on PATH ($10.45 entry) while also holding MSTR
            p_path = next(p for p in filled if p["symbol"] == "PATH")
            p_mstr = next(p for p in filled if p["symbol"] == "MSTR")
            ent_px = p_path["limit_price"]
            acct_held = {
                **acct_mon,
                "cash": round(1182.29 - total_deployed, 2),
                "buying_power": round(1182.29 - total_deployed, 2),
                "positions": {
                    "PATH": {
                        "symbol": "PATH",
                        "quantity": p_path["quantity"],
                        "sellable": p_path["quantity"],
                        "average_cost": ent_px,
                        "market_value": round(p_path["quantity"] * ent_px, 2),
                        "created_at": et_dt.astimezone(timezone.utc).isoformat(),
                    },
                    "MSTR": {
                        "symbol": "MSTR",
                        "quantity": p_mstr["quantity"],
                        "sellable": p_mstr["quantity"],
                        "average_cost": p_mstr["limit_price"],
                        "market_value": round(p_mstr["quantity"] * p_mstr["limit_price"], 2),
                        "created_at": et_dt.astimezone(timezone.utc).isoformat(),
                    },
                },
            }

            # Same-day (2026-12-07) rally to +6% ($11.08) ratchets Step-Floor to +3.0% ($10.76), then dips to $10.70
            # -> Discretionary SAME-DAY profit stop MUST BE BLOCKED by FINRA 4210 PDT guard at $1,182.29 (< $2,000)!
            quotes["PATH"]["bid"] = round(ent_px * 1.06, 2)
            quotes["PATH"]["ask"] = round(ent_px * 1.06 + 0.01, 2)
            acct_held["quotes"] = quotes
            ctrl.monitor_protection(acct_held, session=sess_mon)
            marks_after_rally = ctrl.ledger.get("protection") or {}
            self.assertGreaterEqual(marks_after_rally["PATH"]["stop"], round(ent_px * 1.03, 2))

            quotes["PATH"]["bid"] = round(ent_px * 1.02, 2)  # below +3.0% step-floor, still > entry_cost!
            quotes["PATH"]["ask"] = round(ent_px * 1.02 + 0.01, 2)
            same_day_exits = ctrl.monitor_protection(acct_held, session=sess_mon)
            self.assertEqual(len(same_day_exits), 0, "FINRA 4210 MUST block same-day discretionary equity exit below $2,000!")

            # Next session T+1 (2026-12-08) -> SAME step-floor stop executes cleanly with ZERO PDT token!
            t1_et = datetime(2026, 12, 8, 10, 15, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
            sess_t1 = {
                "open": True,
                "session": "2026-12-08",
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 45.0,
                "observed_at": t1_et.astimezone(timezone.utc).isoformat(),
            }
            t1_exits = ctrl.monitor_protection(acct_held, session=sess_t1)
            self.assertEqual(len(t1_exits), 1)
            self.assertEqual(t1_exits[0]["symbol"], "PATH")
            self.assertEqual(t1_exits[0]["reason"], "stop")
            self.assertEqual(t1_exits[0]["result"]["state"], "filled")

            # Verify deterministic T+3 EOD max-hold exit (15:50 ET on Day T+3 = 2026-12-10)
            p_mstr = next(p for p in filled if p["symbol"] == "MSTR")
            acct_t3 = {
                **acct_mon,
                "positions": {
                    "MSTR": {
                        "symbol": "MSTR",
                        "quantity": p_mstr["quantity"],
                        "sellable": p_mstr["quantity"],
                        "average_cost": p_mstr["limit_price"],
                        "market_value": round(p_mstr["quantity"] * (p_mstr["limit_price"] * 1.01), 2),
                    }
                },
            }
            quotes["MSTR"]["bid"] = round(p_mstr["limit_price"] * 1.01, 2)
            quotes["MSTR"]["ask"] = round(p_mstr["limit_price"] * 1.01 + 0.02, 2)
            t3_et = datetime(2026, 12, 10, 15, 50, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
            sess_t3 = {
                "open": True,
                "session": "2026-12-10",
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 380.0,
                "observed_at": t3_et.astimezone(timezone.utc).isoformat(),
            }
            t3_exits = ctrl.monitor_protection(acct_t3, session=sess_t3)
            self.assertEqual(len(t3_exits), 1)
            self.assertEqual(t3_exits[0]["symbol"], "MSTR")
            self.assertEqual(t3_exits[0]["reason"], "pattern_shape_time_exit")

    def test_05_options_worker_pattern_shape_countertrend_override(self) -> None:
        """Systemic Flush Call bypasses countertrend_r1_falling_knife while non-flush knife remains blocked."""
        base_cand = {
            "symbol": "IBIT",
            "type": "call",
            "spot": 27.55,
            "strike": 27.0,
            "bid": 2.40,
            "ask": 2.50,
            "spread_fraction": 0.0408,
            "dte_days": 21.0,
            "iv": 0.75,
            "greeks": {"delta": 0.58, "gamma": 0.06, "theta": -0.05, "iv": 0.75},
            "underlying_r1": -0.071,  # -7.1% flush!
            "ci_rank_score": -0.65,
            "long_maximum_loss_before_fees": 250.0,
            "liquidity_qualified": True,
        }
        # Without pattern_shape override -> strictly rejected!
        c_knife = dict(base_cand)
        eval_option_eligibility(
            c_knife,
            sym_name="IBIT",
            cat_net=0.0,
            std_candidate_budget=500.0,
            max_candidate_budget=600.0,
            research_bp=1182.29,
            hard_liq_cap=1158.0,
            real_liq=1182.29,
            eff_padding=0.0,
            sniper_mode=True,
            sniper_cfg=self.live_cfg,
        )
        self.assertFalse(c_knife["pre_gpu_qualified"])
        self.assertIn(c_knife.get("rejection_reason"), ("opposing_ci_rank_direction", "countertrend_r1_falling_knife"))

        # With verified Systemic Flush pattern_shape override -> pre_gpu_qualified=True!
        c_spring = {**base_cand, "pattern_shape_aligned": True, "pattern_shape_countertrend_override": True}
        eval_option_eligibility(
            c_spring,
            sym_name="IBIT",
            cat_net=0.0,
            std_candidate_budget=500.0,
            max_candidate_budget=600.0,
            research_bp=1182.29,
            hard_liq_cap=1158.0,
            real_liq=1182.29,
            eff_padding=0.0,
            sniper_mode=True,
            sniper_cfg=self.live_cfg,
        )
        self.assertTrue(c_spring["pre_gpu_qualified"], f"Expected pre_gpu_qualified=True; rejected: {c_spring.get('rejection_reason')}")

    def test_06_weekend_live_quotes_preserve_prior_session_flush_signals(self) -> None:
        """Weekend / off-hours scan with stale last-close live_quotes MUST NOT synthesize a phantom flat bar."""
        with tempfile.TemporaryDirectory() as tmp:
            db_p = Path(tmp) / "discovery.db"
            fri_dt = datetime(2026, 12, 4, tzinfo=timezone.utc)

            def _bars_to(end_dt: datetime, n: int, start_px: float, daily_vol: float, vol_base: float, tail_override=None):
                bs = _make_synthetic_bars(n, start_px=start_px, daily_vol=daily_vol, vol_base=vol_base, tail_override=tail_override)
                return [
                    ((end_dt - timedelta(days=(n - 1 - idx))).strftime("%Y-%m-%d"), row[1], row[2], row[3], row[4], row[5])
                    for idx, row in enumerate(bs)
                ]

            spy_b = _bars_to(
                fri_dt, 140, 580.0, 0.01, 80_000_000.0,
                tail_override=[(-1, (579.0, 580.0, 570.5, 571.0, 95_000_000.0))],
            )
            qqq_b = _bars_to(
                fri_dt, 140, 500.0, 0.012, 60_000_000.0,
                tail_override=[(-1, (499.0, 500.0, 486.0, 487.0, 75_000_000.0))],
            )
            path_b = _bars_to(
                fri_dt, 140, 13.0, 0.03, 5_000_000.0,
                tail_override=[
                    (-2, (12.8, 12.9, 12.1, 12.15, 7_800_000.0)),
                    (-1, (12.0, 12.1, 11.1, 11.15, 9_500_000.0)),
                ],
            )
            _seed_discovery_db(db_p, {"SPY": spy_b, "QQQ": qqq_b, "PATH": path_b})
            sat_et = datetime(2026, 12, 5, 20, 0, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
            legacy_ps_cfg = {**self.live_cfg, "pattern_shape_require_above_sma200": False}
            res = scan_pattern_shape_signals(
                db_p,
                symbols=["SPY", "QQQ", "PATH"],
                live_quotes={"PATH": {"last_trade_price": 11.15}, "SPY": {"last_trade_price": 571.0}},
                now_et=sat_et,
                config=legacy_ps_cfg,
            )
            self.assertFalse(res["market_context"]["use_live_bar"])
            self.assertTrue(res["market_context"]["is_moderate_flush"])
            self.assertIn("PATH", res["option_signals_by_symbol"])
            self.assertEqual(res["option_signals_by_symbol"]["PATH"]["pattern_kind"], "DOUBLE_FLUSH")

    def test_07_dynamic_themes_and_caller_mutation_cannot_corrupt_risk_policy_hash(self) -> None:
        """Regression test (Dec 7, 2026): runtime sector discovery and caller dict mutations must never corrupt RiskManager risk_policy_hash."""
        import copy
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _seed_discovery_db(root / "database/discovery.db", {})
            broker = _FakeBroker({})
            ctrl = Controller(root, broker)
            authorize_policy(
                ctrl.ledger,
                cfg,
                version="pattern_shape_fast_hard_v1",
                asset="equity",
                strategy_id="pattern_shape_swing",
                reference="test-theme-isolation",
                status="production",
            )
            orig_themes_keys = set((ctrl.config.get("themes") or {}).keys())
            orig_risk_hash = compute_policy_manifest(
                ctrl.risk.config,
                asset="equity",
                strategy_id="pattern_shape_swing",
                version="pattern_shape_fast_hard_v1",
            )["risk_policy_hash"]

            # 1) Mutate caller dict and controller's own config themes after construction & reload
            cfg.setdefault("themes", {})["PHANTOM_CALLER_SYM"] = "aerospace"
            ctrl.config.setdefault("themes", {})["PHANTOM_CTRL_SYM"] = "biotech"
            self.assertNotIn("PHANTOM_CALLER_SYM", ctrl.risk.config.get("themes", {}))
            self.assertNotIn("PHANTOM_CTRL_SYM", ctrl.risk.config.get("themes", {}))

            # 2) Verify atomic reload also isolates nested dicts and restores clean themes
            self.assertTrue(ctrl._reload_config_atomic())
            self.assertEqual(set((ctrl.config.get("themes") or {}).keys()), orig_themes_keys)
            ctrl._dynamic_themes["ORCL_DYNAMIC_TEST"] = "enterprise_software"
            self.assertEqual(ctrl._lookup_theme("ORCL_DYNAMIC_TEST"), "enterprise_software")
            self.assertEqual(ctrl._merged_themes().get("ORCL_DYNAMIC_TEST"), "enterprise_software")
            self.assertNotIn("ORCL_DYNAMIC_TEST", ctrl.config.get("themes", {}))
            self.assertNotIn("ORCL_DYNAMIC_TEST", ctrl.risk.config.get("themes", {}))

            # 3) Verify RiskManager.evaluate admits a live pattern_shape_fast_hard_v1 equity intent with exact risk_policy_hash match
            now_iso = utcnow()
            intent = OrderIntent(
                ref_id="eq-theme-iso-1",
                account_number=cfg["account_number"],
                asset="equity",
                symbol="ORCL",
                side="buy",
                quantity=6,
                limit_price=93.50,
                effect="open",
                strategy_id="pattern_shape_swing",
                model_version="pattern_shape_fast_hard_v1",
                theme="enterprise_cloud",
                expected_net_profit=16.50,
                stop_price=86.50,
                planned_loss=42.00,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote={
                    "symbol": "ORCL",
                    "bid": 93.45,
                    "ask": 93.50,
                    "last": 93.48,
                    "observed_at": now_iso,
                    "received_at": now_iso,
                    "source": "robinhood",
                    "synthetic": False,
                    "policy_hash": compute_policy_manifest(
                        self.live_cfg,
                        asset="equity",
                        strategy_id="pattern_shape_swing",
                        version="pattern_shape_fast_hard_v1",
                    )["policy_hash"],
                },
                market_hours="regular_hours",
            )
            account = {
                "account_number": cfg["account_number"],
                "complete": True,
                "source": "robinhood",
                "synthetic": False,
                "equity": 1182.29,
                "cash": 1182.29,
                "buying_power": 1182.29,
                "unsettled_funds": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "positions": {},
                "option_positions": {},
                "option_exposure": {},
                "theme_exposure": {},
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "orders": [],
                "observed_at": now_iso,
                "received_at": now_iso,
            }
            dec = ctrl.risk.evaluate(intent, account)
            self.assertTrue(dec.allowed, f"Expected equity admission after theme isolation; got: {dec.reason} ({dec.binding_constraint})")
            self.assertEqual(
                compute_policy_manifest(
                    ctrl.risk.config,
                    asset="equity",
                    strategy_id="pattern_shape_swing",
                    version="pattern_shape_fast_hard_v1",
                )["risk_policy_hash"],
                orig_risk_hash,
            )

            # 4) Verify seed_protection preserves/heals pattern_shape_swing stops when a resting limit fills on a later cycle
            ctrl.ledger.set("pattern_shape_equities", {
                "ORCL": {
                    "symbol": "ORCL",
                    "family": "CAP_SPRING",
                    "pattern_kind": "DOUBLE_FLUSH",
                    "entry_price": 93.26,
                    "stop_price": 86.27,
                    "target_price": 116.58,
                    "max_hold_days": 3,
                    "session": "2026-12-07",
                }
            })
            ctrl.ledger.set("protection", {
                "ORCL": {
                    "position_id": "test-migrated",
                    "high": 93.40,
                    "stop": 91.39,
                    "target": 116.58,
                    "trail_fraction": 0.02,
                    "source": "migrated_existing_exit_policy",
                }
            })
            acct_held = {
                **account,
                "positions": {"ORCL": {"quantity": 6.0, "average_cost": 93.26, "market_value": 560.40}},
            }
            healed = ctrl.seed_protection(acct_held, quotes={"ORCL": {"bid": 93.40, "ask": 93.44, "last_trade_price": 93.42}})
            self.assertEqual(healed["ORCL"]["source"], "pattern_shape_swing")
            self.assertAlmostEqual(healed["ORCL"]["stop"], 86.27, places=2)
            self.assertAlmostEqual(healed["ORCL"]["trail_fraction"], 0.075, places=3)
            self.assertEqual(healed["ORCL"]["max_hold_days"], 3)

    def test_08_post_fill_settlement_lag_guard_prevents_phantom_halt_but_catches_real_crash(self) -> None:
        """Dec 7, 2026 replay: single-tick broker post-fill cash lag must not latch weekly halt, while persistent drop or real crash latches immediately."""
        from trading_control.accounting import apply_risk_marks_atomic, get_halt_reasons
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            ledger = Ledger(root / "database/control.db")
            cfg = dict(self.live_cfg)

            # 1) Baseline Monday RTH equity $1,182.29
            apply_risk_marks_atomic(ledger, cfg, 1182.29, "2026-12-07T17:10:00Z")
            self.assertIsNone(ledger.get("halt"))

            # 2) 1.4s after selling 3 ORCL ($279.24), broker returns phantom $897.00 (-$285.29) before cash posts
            apply_risk_marks_atomic(
                ledger,
                cfg,
                897.00,
                "2026-12-07T18:02:07Z",
                pending_fill_proceeds_usd=279.24,
            )
            self.assertIsNone(ledger.get("halt"), "Single-tick post-fill lag artifact must NOT latch halt")
            self.assertEqual(get_halt_reasons(ledger), {})

            # 3) Next cycle 20s later: cash proceeds posted, equity recovers to $1,176.00 -> stays clean
            m_rec = apply_risk_marks_atomic(
                ledger,
                cfg,
                1176.00,
                "2026-12-07T18:02:27Z",
                pending_fill_proceeds_usd=279.24,
            )
            self.assertIsNone(ledger.get("halt"))
            self.assertEqual(int(m_rec.get("fill_lag_confirmations") or 0), 0)

            # 4) If drop genuinely persists for 2 consecutive ticks even with recent sell, halt MUST latch!
            apply_risk_marks_atomic(ledger, cfg, 897.00, "2026-12-07T18:03:00Z", pending_fill_proceeds_usd=279.24)
            self.assertIsNone(ledger.get("halt"))
            apply_risk_marks_atomic(ledger, cfg, 896.50, "2026-12-07T18:03:20Z", pending_fill_proceeds_usd=279.24)
            self.assertIsNotNone(ledger.get("halt"))
            self.assertIn("risk_daily", get_halt_reasons(ledger))
            self.assertIn("risk_weekly", get_halt_reasons(ledger))

        # 5) Real market crash with NO recent sell proceeds latches IMMEDIATELY on tick 1
        with tempfile.TemporaryDirectory() as td2:
            ledger2 = Ledger(Path(td2) / "control.db")
            cfg2 = dict(self.live_cfg)
            apply_risk_marks_atomic(ledger2, cfg2, 1182.29, "2026-12-07T17:10:00Z")
            apply_risk_marks_atomic(ledger2, cfg2, 950.00, "2026-12-07T17:10:20Z", pending_fill_proceeds_usd=0.0)
            self.assertIsNotNone(ledger2.get("halt"), "Genuine flash crash without recent fill must halt immediately")
            self.assertIn("risk_daily", get_halt_reasons(ledger2))
            self.assertIn("risk_weekly", get_halt_reasons(ledger2))

    def test_09_recirculation_harvester_protects_pattern_shape_and_same_day_pdt_positions(self) -> None:
        """Dec 7, 2026 replay: capital_recirculation_harvester must NEVER trim pattern_shape_swing or same-day PDT positions."""
        import copy
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")
            # Seed 6 recent SPY/QQQ daily bars matching Dec 9 (negative 5-day lookback, green live bounce)
            _seed_discovery_db(root / "database/discovery.db", {
                "SPY": [
                    ("2026-12-02", 736.0, 738.0, 735.0, 736.5, 70_000_000.0),
                    ("2026-12-03", 736.0, 737.0, 732.0, 733.0, 72_000_000.0),
                    ("2026-12-04", 732.0, 733.0, 727.0, 728.0, 80_000_000.0),
                    ("2026-12-07", 727.0, 728.0, 720.0, 721.1, 85_000_000.0),
                    ("2026-12-08", 721.5, 725.0, 721.0, 724.0, 74_000_000.0),
                ],
                "QQQ": [
                    ("2026-12-02", 664.0, 666.0, 663.0, 664.5, 55_000_000.0),
                    ("2026-12-03", 664.0, 665.0, 659.0, 660.0, 56_000_000.0),
                    ("2026-12-04", 659.0, 660.0, 653.0, 654.4, 62_000_000.0),
                    ("2026-12-07", 653.0, 654.0, 643.0, 644.2, 68_000_000.0),
                    ("2026-12-08", 644.5, 650.5, 644.0, 649.73, 58_000_000.0),
                ],
            })
            now_iso = utcnow()
            quotes = {
                "WULF": {"symbol": "WULF", "bid": 10.34, "ask": 10.36, "last": 10.35, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "ORCL": {"symbol": "ORCL", "bid": 93.08, "ask": 93.12, "last": 93.10, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "AMD": {"symbol": "AMD", "bid": 145.00, "ask": 145.05, "last": 145.02, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
            }
            broker = _FakeBroker(quotes)
            ctrl = Controller(root, broker)
            ctrl.ledger.set("pattern_shape_equities", {
                "WULF": {"symbol": "WULF", "family": "CAP_SPRING", "pattern_kind": "DOUBLE_FLUSH", "session": "2026-12-07"},
                "ORCL": {"symbol": "ORCL", "family": "CAP_SPRING", "pattern_kind": "DOUBLE_FLUSH", "session": "2026-12-07"},
            })
            ctrl.ledger.set("protection", {
                "WULF": {"is_pattern_shape": True, "source": "pattern_shape_swing", "stop": 9.65},
                "ORCL": {"is_pattern_shape": True, "source": "pattern_shape_swing", "stop": 86.27},
            })
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True})

            session = {"open": True, "session": "2026-12-07", "market_hours": "regular_hours", "is_extended": False}
            # Both WULF/ORCL are pattern_shape AND same-day buys; AMD is non-pattern-shape but SAME-DAY buy (PDT-restricted < $25k)
            account = {
                "account_number": cfg["account_number"],
                "complete": True,
                "source": "robinhood",
                "synthetic": False,
                "equity": 1180.00,
                "cash": 49.74,
                "buying_power": 49.74,
                "unsettled_funds": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "allow_self_healing_pivot": True,
                "positions": {
                    "WULF": {"quantity": 55.0, "intraday_quantity": 55.0, "average_cost": 10.42, "market_value": 568.70},
                    "ORCL": {"quantity": 6.0, "intraday_quantity": 6.0, "average_cost": 93.26, "market_value": 558.48},
                    "AMD": {"quantity": 2.0, "intraday_quantity": 2.0, "average_cost": 140.00, "market_value": 290.00},
                },
                "option_positions": {},
                "option_exposure": {},
                "theme_exposure": {},
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "orders": [
                    {"symbol": "WULF", "side": "buy", "state": "filled", "quantity": 55.0, "cumulative_quantity": 55.0, "created_at": "2026-12-07T17:10:33Z"},
                    {"symbol": "ORCL", "side": "buy", "state": "filled", "quantity": 6.0, "cumulative_quantity": 6.0, "created_at": "2026-12-07T17:11:40Z"},
                    {"symbol": "AMD", "side": "buy", "state": "filled", "quantity": 2.0, "cumulative_quantity": 2.0, "created_at": "2026-12-07T15:00:00Z"},
                ],
                "quotes": quotes,
                "observed_at": now_iso,
                "received_at": now_iso,
            }
            cand = {"symbol": "IBIT", "type": "put", "option_type": "put", "ask": 2.28}
            res = ctrl._propose_recirculation_trim(
                account,
                needed_cash=228.0,
                candidate_symbol="IBIT",
                candidate_posterior=0.88,
                session=session,
                market_hours="regular_hours",
                is_extended=False,
                for_option=True,
                dynamic_scale=1.05,
                has_catalyst=True,
                candidate=cand,
                physics_map={"IBIT": {"fokker_planck_pinn_drift": -0.02}},
            )
            self.assertIsNone(res, f"Recirculation must NOT trim pattern_shape_swing or same-day PDT holdings; got: {res}")
            self.assertEqual(len(broker.submitted), 0)

    def test_10_all_weather_breadth_recovery_flips_stale_bear_regime_without_weakening_crash_guard(self) -> None:
        """Dec 9, 2026 replay: 2-day green QQQ + easing VIX de-escalates stale BEAR_DEFENSIVE, while VIX spike stays BEAR_DEFENSIVE."""
        import copy
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")
            # Seed 6 recent SPY/QQQ daily bars matching Dec 9 (negative 5-day lookback, green live bounce)
            _seed_discovery_db(root / "database/discovery.db", {
                "SPY": [
                    ("2026-12-02", 736.0, 738.0, 735.0, 736.5, 70_000_000.0),
                    ("2026-12-03", 736.0, 737.0, 732.0, 733.0, 72_000_000.0),
                    ("2026-12-04", 732.0, 733.0, 727.0, 728.0, 80_000_000.0),
                    ("2026-12-07", 727.0, 728.0, 720.0, 721.1, 85_000_000.0),
                    ("2026-12-08", 721.5, 725.0, 721.0, 724.0, 74_000_000.0),
                ],
                "QQQ": [
                    ("2026-12-02", 664.0, 666.0, 663.0, 664.5, 55_000_000.0),
                    ("2026-12-03", 664.0, 665.0, 659.0, 660.0, 56_000_000.0),
                    ("2026-12-04", 659.0, 660.0, 653.0, 654.4, 62_000_000.0),
                    ("2026-12-07", 653.0, 654.0, 643.0, 644.2, 68_000_000.0),
                    ("2026-12-08", 644.5, 650.5, 644.0, 649.73, 58_000_000.0),
                ],
            })
            now_iso = utcnow()
            broker = _FakeBroker({})
            ctrl = Controller(root, broker)
            # Negative 5-day lookback from prior week, healthy breadth & green live tape
            feats = {
                "SPY": {"features": [-0.015, -0.02, 0.012]},
                "QQQ": {"features": [-0.020, -0.025, 0.015]},
                "NVDA": {"features": [0.02, 0.05, 0.03]},
                "ORCL": {"features": [0.03, 0.06, 0.025]},
                "MSTR": {"features": [0.04, 0.08, 0.04]},
                "COIN": {"features": [0.05, 0.09, 0.04]},
                "HOOD": {"features": [0.03, 0.05, 0.03]},
                "IBIT": {"features": [0.02, 0.03, 0.025]},
            }
            ctrl.ledger.set("momentum_features", feats)
            ctrl.ledger.set("macro_indices", {
                "observed_at": now_iso,
                "vix_level": 20.73,
                "vix_change_pct": -0.035,
                "vix_velocity_15m": -0.005,
                "vix_velocity_60m": -0.028,
                "vix_spike_alert": False,
                "spx_intraday_slope": 0.0005,
            })
            acct_rec = {
                "quotes": {
                    "SPY": {"last_trade_price": 725.0, "previous_close": 724.0, "adjusted_previous_close": 724.0, "bid": 724.95, "ask": 725.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                    "QQQ": {"last_trade_price": 654.0, "previous_close": 649.73, "adjusted_previous_close": 649.73, "bid": 653.95, "ask": 654.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                }
            }
            reg_rec = ctrl.compute_market_regime(account=acct_rec, physics_map={})
            self.assertTrue(reg_rec["intraday_bull_reversal"], f"Expected V-recovery intraday_bull_reversal=True; got {reg_rec}")
            self.assertEqual(reg_rec["regime"], "NEUTRAL_ROTATION")

            # Now simulate live VIX crash shock -> MUST stay strictly BEAR_DEFENSIVE
            ctrl.ledger.set("macro_indices", {
                "observed_at": now_iso,
                "vix_level": 25.5,
                "vix_change_pct": 0.11,
                "vix_velocity_15m": 0.06,
                "vix_velocity_60m": 0.09,
                "vix_spike_alert": True,
                "spx_intraday_slope": -0.008,
            })
            acct_crash = {
                "quotes": {
                    "SPY": {"last_trade_price": 715.0, "previous_close": 724.0, "adjusted_previous_close": 724.0, "bid": 714.95, "ask": 715.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                    "QQQ": {"last_trade_price": 638.0, "previous_close": 649.73, "adjusted_previous_close": 649.73, "bid": 637.95, "ask": 638.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                }
            }
            reg_crash = ctrl.compute_market_regime(account=acct_crash, physics_map={})
            self.assertFalse(reg_crash["intraday_bull_reversal"])
            self.assertEqual(reg_crash["regime"], "BEAR_DEFENSIVE")

    def test_11_oracle_and_intraday_reversal_unlock_option_confluence_in_any_regime(self) -> None:
        """All-weather confluence: Oracle conviction unlocks calls in lagging BEAR and puts in lagging BULL, while VIX panic still blocks calls."""
        from trading_control.behavioral_governor import evaluate_option_confluence_and_apex

        # 1) High-conviction Oracle CALL in lagging BEAR_DEFENSIVE (no VIX spike) -> PASSES
        res_call_ok = evaluate_option_confluence_and_apex(
            symbol="MSTR",
            option_type="call",
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bearish": True, "intraday_bull_reversal": False, "vix_spike_alert": False},
            l2_obi=0.06,
            fp_drift=0.02,
            net_nlp=0.10,
            underlying_r1=0.025,
            gpu_mc_pop=0.56,
            gpu_pathwise_ev=9.0,
            oracle_conviction=3.45,
            oracle_side="long",
            min_aligned_signals=3,
        )
        self.assertTrue(res_call_ok["passed"], f"Expected Oracle-backed call to pass lagging BEAR; got: {res_call_ok}")
        self.assertEqual(res_call_ok["signals"].get("clairvoyant_oracle"), 1)

        # 2) Same CALL during active VIX panic shock -> STILL VETOED
        res_call_vix = evaluate_option_confluence_and_apex(
            symbol="MSTR",
            option_type="call",
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bearish": True, "intraday_bull_reversal": False, "vix_spike_alert": True},
            l2_obi=0.06,
            fp_drift=0.02,
            net_nlp=0.10,
            underlying_r1=0.025,
            gpu_mc_pop=0.56,
            gpu_pathwise_ev=9.0,
            oracle_conviction=3.45,
            oracle_side="long",
            min_aligned_signals=3,
        )
        self.assertFalse(res_call_vix["passed"])
        self.assertIn("counter_macro_regime_unconfirmed", str(res_call_vix.get("rejection_reason") or ""))

        # 3) Symmetric high-conviction Oracle PUT in lagging BULL_EXPANSION -> PASSES
        res_put_ok = evaluate_option_confluence_and_apex(
            symbol="PATH",
            option_type="put",
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
            l2_obi=-0.08,
            fp_drift=-0.02,
            net_nlp=-0.10,
            underlying_r1=-0.025,
            gpu_mc_pop=0.56,
            gpu_pathwise_ev=9.0,
            oracle_conviction=3.20,
            oracle_side="short",
            min_aligned_signals=3,
        )
        self.assertTrue(res_put_ok["passed"], f"Expected Oracle-backed put to pass lagging BULL; got: {res_put_ok}")
        self.assertEqual(res_put_ok["signals"].get("clairvoyant_oracle"), 1)

    def test_12_all_weather_oracle_bull_breakout_and_bull_engulf_idle_cash_unlock(self) -> None:
        """All-weather equity shapes: Oracle BULL_BREAKOUT fires on calm/green days AND BULL_ENGULF deploys idle cash even with 1 held runner."""
        import copy
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            wed_dt = datetime(2026, 12, 9, tzinfo=timezone.utc)
            def _bars_to(end_dt: datetime, n: int, start_px: float, daily_vol: float, vol_base: float, tail_override=None):
                bs = _make_synthetic_bars(n, start_px=start_px, daily_vol=daily_vol, vol_base=vol_base, tail_override=tail_override)
                return [
                    ((end_dt - timedelta(days=(n - 1 - idx))).strftime("%Y-%m-%d"), row[1], row[2], row[3], row[4], row[5])
                    for idx, row in enumerate(bs)
                ]

            spy_b = _bars_to(
                wed_dt, 140, 720.0, 0.008, 70_000_000.0,
                tail_override=[
                    (-2, (723.0, 724.5, 722.5, 724.0, 70_000_000.0)),
                    (-1, (724.2, 726.5, 723.8, 726.0, 75_000_000.0)),
                ],
            )
            qqq_b = _bars_to(
                wed_dt, 140, 645.0, 0.010, 55_000_000.0,
                tail_override=[
                    (-2, (648.0, 650.0, 647.5, 649.5, 55_000_000.0)),
                    (-1, (649.8, 654.8, 649.5, 654.5, 60_000_000.0)),
                ],
            )
            # MSTR clean non-exhausted Oracle breakout bar (+3.4%, CLV=0.85, vr=1.4x) on green day
            mstr_b = _bars_to(
                wed_dt, 140, 62.0, 0.032, 6_000_000.0,
                tail_override=[
                    (-3, (61.5, 62.5, 60.8, 61.2, 6_000_000.0)),
                    (-2, (61.3, 62.0, 60.5, 61.0, 5_800_000.0)),
                    (-1, (61.2, 63.4, 61.1, 63.1, 8_500_000.0)),
                ],
            )
            _seed_discovery_db(root / "database/discovery.db", {"SPY": spy_b, "QQQ": qqq_b, "MSTR": mstr_b})

            # Seed temporary clairvoyant_oracle.sqlite with pending 3.35-conviction MSTR long match
            from contextlib import closing
            ora_p = root / "database/clairvoyant_oracle.sqlite"
            with closing(sqlite3.connect(ora_p)) as oconn:
                oconn.execute(
                    "CREATE TABLE oracle_live_matches (symbol TEXT, side TEXT, oracle_conviction REAL, expected_3d_pct REAL, outcome_status TEXT, as_of_date TEXT)"
                )
                oconn.execute(
                    "INSERT INTO oracle_live_matches VALUES ('MSTR', 'long', 3.35, 5.4, 'pending', '2026-12-09')"
                )
                oconn.commit()

            wed_et = datetime(2026, 12, 9, 15, 45, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
            res = scan_pattern_shape_signals(
                root / "database/discovery.db",
                symbols=["SPY", "QQQ", "MSTR"],
                live_quotes={},
                now_et=wed_et,
                config=cfg,
            )
            eq_syms = {c["symbol"]: c for c in res["equity_candidates"]}
            self.assertIn("MSTR", eq_syms, f"Expected Oracle BULL_BREAKOUT for MSTR on green day; got {res}")
            self.assertEqual(eq_syms["MSTR"]["family"], "BULL_BREAKOUT")
            self.assertEqual(eq_syms["MSTR"]["pattern_kind"], "ORACLE_BULL_BREAKOUT")

    def test_13_stale_bar_freshness_gate_blocks_phantom_multiday_flush_and_bridges_live_quote(self) -> None:
        """Dec 10, 2026 replay: stale 3-day-old ROST flush bar must NEVER leak into live deep-flush scan, while live-quoted gap-down with 1-day-lagged bar cleanly bridges previous_close."""
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "discovery.db"
            wed_dt = datetime(2026, 12, 9, tzinfo=timezone.utc)
            mon_dt = datetime(2026, 12, 7, tzinfo=timezone.utc)
            tue_dt = datetime(2026, 12, 8, tzinfo=timezone.utc)

            def _bars_to(end_dt: datetime, n: int, start_px: float, daily_vol: float, vol_base: float, tail_override=None):
                bs = _make_synthetic_bars(n, start_px=start_px, daily_vol=daily_vol, vol_base=vol_base, tail_override=tail_override)
                return [
                    ((end_dt - timedelta(days=(n - 1 - idx))).strftime("%Y-%m-%d"), row[1], row[2], row[3], row[4], row[5])
                    for idx, row in enumerate(bs)
                ]

            spy_b = _bars_to(wed_dt, 140, 725.0, 0.008, 70_000_000.0, [(-1, (724.0, 725.5, 723.5, 724.75, 70_000_000.0))])
            qqq_b = _bars_to(wed_dt, 140, 650.0, 0.010, 55_000_000.0, [(-1, (650.0, 654.0, 649.5, 653.69, 55_000_000.0))])
            # ROST stuck on Monday 2026-12-07 with a flush candle (NOT in live_quotes!)
            rost_stale = _bars_to(
                mon_dt, 140, 205.0, 0.022, 3_000_000.0,
                tail_override=[
                    (-2, (206.0, 207.0, 204.0, 205.03, 3_000_000.0)),
                    (-1, (204.5, 205.0, 196.0, 196.77, 5_500_000.0)),
                ],
            )
            # PATH 1-day behind (2026-12-08) in discovery.db, WITH live quote on Thu 2026-12-10 carrying previous_close=10.00 -> live 9.45 (-5.5% exact r1!)
            path_lag = _bars_to(
                tue_dt, 140, 11.5, 0.032, 8_000_000.0,
                tail_override=[
                    (-3, (11.2, 11.4, 11.0, 11.10, 8_000_000.0)),
                    (-2, (11.0, 11.1, 10.6, 10.65, 9_000_000.0)),
                    (-1, (10.6, 10.7, 10.3, 10.35, 9_500_000.0)),
                ],
            )
            _seed_discovery_db(db_p, {"SPY": spy_b, "QQQ": qqq_b, "ROST": rost_stale, "PATH": path_lag})

            thu_et = datetime(2026, 12, 10, 9, 42, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
            live_q = {
                "SPY": {"bid": 717.30, "ask": 717.40, "last": 717.35, "previous_close": 724.75},
                "QQQ": {"bid": 645.00, "ask": 645.10, "last": 645.05, "previous_close": 653.69},
                "PATH": {"bid": 9.44, "ask": 9.46, "last": 9.45, "previous_close": 10.00},
            }
            legacy_midday_cfg = {
                **self.live_cfg,
                "pattern_shape_allow_midday_panic_override": True,
                "pattern_shape_require_above_sma200": False,
            }
            res = scan_pattern_shape_signals(
                db_p,
                symbols=["SPY", "QQQ", "ROST", "PATH"],
                live_quotes=live_q,
                now_et=thu_et,
                config=legacy_midday_cfg,
            )
            self.assertTrue(res["market_context"]["use_live_bar"])
            self.assertTrue(res["market_context"]["is_deep_flush"])
            eq_by_sym = {c["symbol"]: c for c in res["equity_candidates"]}
            self.assertNotIn("ROST", eq_by_sym, f"Stale 2026-12-07 ROST bar must NEVER leak into live 2026-12-10 scan; got {eq_by_sym}")
            self.assertIn("PATH", eq_by_sym, f"Live-quoted PATH with previous_close bridge should qualify; got {res}")
            self.assertEqual(eq_by_sym["PATH"]["bar_date"], "2026-12-10")
            # Exact r1 = 9.45 / 10.00 - 1.0 = -0.055 (NOT distorted 9.45 / 10.35 - 1.0 = -0.087!)
            self.assertAlmostEqual(eq_by_sym["PATH"]["r1"], -0.055, places=3)

    def test_14_clairvoyant_oracle_overlays_fresh_discovery_bars_onto_static_stooq_cache(self) -> None:
        """Dec 10, 2026 replay: ClairvoyantCorrelationOracle must append strictly newer discovery.db bars onto static daily_us_cache."""
        import numpy as np
        from trading_control.clairvoyant_oracle import ClairvoyantCorrelationOracle

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            _seed_discovery_db(root / "database/discovery.db", {
                "ORCL": [
                    ("2026-12-04", 97.0, 98.0, 96.5, 97.52, 20_000_000.0),
                    ("2026-12-07", 94.0, 95.5, 92.8, 93.26, 25_000_000.0),
                    ("2026-12-08", 94.5, 97.8, 94.0, 97.18, 24_000_000.0),
                    ("2026-12-09", 97.5, 101.4, 97.1, 99.35, 26_450_000.0),
                ],
            })
            ora = ClairvoyantCorrelationOracle(root=root)
            ny_tz = zoneinfo.ZoneInfo("America/New_York")
            dec4_ep = int(datetime(2026, 12, 4, 9, 30, tzinfo=ny_tz).astimezone(timezone.utc).timestamp())
            fake_base = {
                "ts_utc": np.asarray([dec4_ep - 86400, dec4_ep], dtype=np.int64),
                "open": np.asarray([98.0, 97.0], dtype=np.float32),
                "high": np.asarray([99.0, 98.0], dtype=np.float32),
                "low": np.asarray([97.5, 96.5], dtype=np.float32),
                "close": np.asarray([98.5, 97.52], dtype=np.float32),
                "volume": np.asarray([19_000_000.0, 20_000_000.0], dtype=np.float32),
            }
            overlays = ora._load_fresh_daily_overlays(["ORCL"], max_date="2026-12-10")
            with patch.object(ora.mtf.s1d, "get_arrays", return_value=fake_base):
                merged = ora._get_fresh_daily_arrays("ORCL", overlays)
            self.assertIsNotNone(merged)
            # Dec 4 must not be duplicated; Dec 7, Dec 8, Dec 9 must be appended -> 2 + 3 = 5 bars!
            self.assertEqual(merged["close"].shape[0], 5)
            self.assertAlmostEqual(float(merged["close"][-1]), 99.35, places=2)
            last_dt = datetime.fromtimestamp(int(merged["ts_utc"][-1]), tz=timezone.utc).astimezone(ny_tz)
            self.assertEqual(last_dt.strftime("%Y-%m-%d"), "2026-12-09")
            self.assertNotEqual(last_dt.weekday(), 4, "Wed Dec 9 must NOT be misclassified as Friday!")

    def test_15_live_flush_probe_prefetch_discovers_unquoted_oversold_spring(self) -> None:
        """Dec 10, 2026 midday upgrade: Controller pre-fetches top oversold unquoted symbols (e.g. PATH/MSTR) during live deep flush."""
        import copy
        from trading_control.pattern_shape_engine import select_live_flush_probe_symbols

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(self.live_cfg)
            cfg["options_trading_enabled"] = False
            cfg["omni_all_weather_enabled"] = False
            cfg["pattern_shape_allow_midday_panic_override"] = True
            cfg["pattern_shape_require_above_sma200"] = False
            (root / "trading_control/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            wed_dt = datetime(2026, 12, 9, tzinfo=timezone.utc)
            def _bars_to(end_dt: datetime, n: int, start_px: float, daily_vol: float, vol_base: float, tail_override=None):
                bs = _make_synthetic_bars(n, start_px=start_px, daily_vol=daily_vol, vol_base=vol_base, tail_override=tail_override)
                return [
                    ((end_dt - timedelta(days=(n - 1 - idx))).strftime("%Y-%m-%d"), row[1], row[2], row[3], row[4], row[5])
                    for idx, row in enumerate(bs)
                ]

            spy_b = _bars_to(wed_dt, 140, 725.0, 0.008, 70_000_000.0, [(-1, (724.0, 725.5, 723.5, 724.75, 70_000_000.0))])
            qqq_b = _bars_to(wed_dt, 140, 650.0, 0.010, 55_000_000.0, [(-1, (650.0, 654.0, 649.5, 653.69, 55_000_000.0))])
            # Oversold PATH (NOT in initial account['quotes']!) primed to trigger HB_SPRING once live quote is pre-fetched
            path_b = _bars_to(
                wed_dt, 140, 12.0, 0.032, 8_000_000.0,
                tail_override=[
                    (-4, (11.5, 11.7, 11.2, 11.30, 8_000_000.0)),
                    (-3, (11.2, 11.3, 10.7, 10.80, 9_000_000.0)),
                    (-2, (10.7, 10.8, 10.2, 10.30, 9_500_000.0)),
                    (-1, (10.2, 10.3, 9.75, 9.80, 10_000_000.0)),
                ],
            )
            _seed_discovery_db(root / "database/discovery.db", {"SPY": spy_b, "QQQ": qqq_b, "PATH": path_b})

            # 1) Selector picks unquoted PATH
            probes = select_live_flush_probe_symbols(
                root / "database/discovery.db",
                existing_quotes=["SPY", "QQQ"],
                config=cfg,
                max_probe=20,
            )
            self.assertIn("PATH", probes)

            # 2) Controller._screen_entries_impl starts with ONLY SPY & QQQ in account['quotes'],
            #    pre-fetches PATH from broker, and executes HB_SPRING cleanly!
            now_iso = utcnow()
            broker_quotes = {
                "SPY": {"bid": 712.10, "ask": 712.20, "last_trade_price": 712.15, "previous_close": 724.75, "observed_at": now_iso},
                "QQQ": {"bid": 642.05, "ask": 642.15, "last_trade_price": 642.10, "previous_close": 653.69, "observed_at": now_iso},
                "PATH": {"bid": 9.29, "ask": 9.31, "last_trade_price": 9.30, "open": 9.75, "high": 9.76, "low": 9.28, "previous_close": 9.80, "volume": 16_000_000, "observed_at": now_iso},
            }
            broker = _FakeBroker(broker_quotes)
            ctrl = Controller(root, broker)
            authorize_policy(
                ctrl.ledger,
                cfg,
                version="pattern_shape_fast_hard_v1",
                asset="equity",
                strategy_id="pattern_shape_swing",
                reference="test-live-probe",
                status="production",
            )
            thu_et = datetime(2026, 12, 10, 11, 30, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
            sess_thu = {
                "open": True,
                "session": "2026-12-10",
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 120.0,
                "observed_at": thu_et.astimezone(timezone.utc).isoformat(),
            }
            acct_thu = {
                "account_number": cfg["account_number"],
                "complete": True,
                "source": "robinhood",
                "synthetic": False,
                "equity": 1195.0,
                "cash": 897.27,
                "buying_power": 897.27,
                "unsettled_funds": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {},
                "option_positions": {},
                "option_exposure": {},
                "theme_exposure": {},
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "orders": [],
                "quotes": {
                    "SPY": {**broker_quotes["SPY"], "symbol": "SPY", "last": 712.15, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                    "QQQ": {**broker_quotes["QQQ"], "symbol": "QQQ", "last": 642.10, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                },
                "observed_at": now_iso,
                "received_at": now_iso,
            }
            with patch("trading_control.service.market_session", return_value=sess_thu):
                props = ctrl._screen_entries_impl(acct_thu)
            filled_syms = [p["symbol"] for p in props if p.get("strategy") == "pattern_shape_swing" and p.get("result", {}).get("state") == "filled"]
            self.assertIn("PATH", filled_syms, f"Expected pre-fetched PATH CAP_SPRING fill; got {props}")


if __name__ == "__main__":
    unittest.main()
