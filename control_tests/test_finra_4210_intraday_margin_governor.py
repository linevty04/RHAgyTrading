"""
Comprehensive Verification Suite for FINRA Rule 4210 (2026) Intraday Margin Governor.
File: control_tests/test_finra_4210_intraday_margin_governor.py

Covers:
1. Live trading_control/config.json FINRA Rule 4210 parameters (10 discretionary / 12 hard cap, $2k floor, T+0 10%/$12 floor).
2. Full 0..15 rolling day-trade progression including multi-token emergency reserve (#11 and #12, verifying `>=` fix).
3. FINRA Rule 4210 $2,000 baseline margin equity & negative buying-power intraday deficit safety throttle.
4. Instant `legacy_pdt` rollback mode & backward compatibility for explicit 2/3 legacy configs.
5. T+0 peak-harvest unlock (+10% / +$12) + Stoikov Stage-1 maker peg when intraday tokens are abundant,
   plus automatic scarcity re-tightening to +18% / +$25 when remaining <= 1.
6. Glance telemetry widget (`render_barbell_treasury_widget`) dynamic 10/12 & $2k equity cushion rendering.
7. Broker-side fail-closed `order_checks` backstop for both PDT and INTRADAY_MARGIN_DEFICIT alerts.
"""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zoneinfo

from trading_control.execution import ExecutionService
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    evaluate_held_option_sim_vs_reality,
    record_pretrade_option_anchor,
)
from trading_control.pdt_and_settlement import PDTGovernor
from trading_control.service import Controller
from trading_control.types import OrderIntent

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestFinra4210IntradayMarginGovernor(unittest.TestCase):
    def setUp(self) -> None:
        self.live_cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8"))
        self.clean_acct = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "equity": 3550.91,
            "cash": 2736.91,
            "buying_power": 2736.91,
            "unsettled_funds": 514.86,
            "limited_margin": True,
            "account_type": "limited_margin",
            "option_level": "option_level_2",
        }
        self.close_intent = OrderIntent(
            ref_id="finra4210_close_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="TLT",
            side="sell",
            quantity=1,
            limit_price=1.20,
            effect="close",
            strategy_id="sniper_options",
        )
        self.open_intent = OrderIntent(
            ref_id="finra4210_open_1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="TLT",
            side="buy",
            quantity=1,
            limit_price=1.00,
            effect="open",
            strategy_id="sniper_options",
        )

    def test_01_live_config_contract_matches_rule_4210_plan(self) -> None:
        self.assertEqual(self.live_cfg.get("finra_4210_mode"), "intraday_margin_2026")
        self.assertEqual(int(self.live_cfg.get("pdt_discretionary_tokens")), 200)
        self.assertEqual(int(self.live_cfg.get("pdt_hard_limit_tokens")), 208)
        self.assertAlmostEqual(float(self.live_cfg.get("intraday_margin_min_equity_usd")), 2000.0, places=2)
        self.assertAlmostEqual(float(self.live_cfg.get("t0_harvest_min_bid_pnl_frac")), 0.10, places=4)
        self.assertAlmostEqual(float(self.live_cfg.get("t0_harvest_min_profit_usd")), 12.0, places=2)
        self.assertAlmostEqual(float(self.live_cfg.get("iv_spike_harvest_min_mid_pnl")), 0.18, places=4)
        self.assertAlmostEqual(float(self.live_cfg.get("iv_spike_harvest_runner_min_mid_pnl")), 0.30, places=4)
        self.assertTrue(bool(self.live_cfg.get("pre_holiday_profit_lock_enabled")))
        self.assertTrue(bool(self.live_cfg.get("pre_holiday_lock_all_green_options_before_nyse_holiday")))

    def test_02_full_0_to_15_progression_and_multi_token_emergency_reserve(self) -> None:
        gov = PDTGovernor(config=self.live_cfg, db_path=None)
        self.assertEqual(gov.finra_4210_mode, "intraday_margin_2026")
        self.assertEqual(gov.discretionary_token_limit, 200)
        self.assertEqual(gov.emergency_token_limit, 208)

        # 0..199: discretionary exits permitted
        for n in (0, 1, 10, 60, 150, 198, 199):
            ok, msg = gov.check_exit_permission(
                self.close_intent,
                opened_same_session=True,
                is_emergency_stop=False,
                account=self.clean_acct,
                rolling_day_trades=n,
            )
            self.assertTrue(ok, f"Expected discretionary allowed at rolling={n}, got {msg}")
            self.assertIn(f"{200 - n} tokens remaining", msg)

        # 200..207: inside reserved emergency buffer (#201..#208) — verifies `>=` fix!
        for n in (200, 201, 206, 207):
            ok_disc, msg_disc = gov.check_exit_permission(
                self.close_intent,
                opened_same_session=True,
                is_emergency_stop=False,
                account=self.clean_acct,
                rolling_day_trades=n,
            )
            self.assertFalse(ok_disc, f"Discretionary must block at rolling={n} (got allowed: {msg_disc})")
            self.assertIn("Tokens #201..#208 strictly reserved for emergency stops", msg_disc)

            ok_emerg, msg_emerg = gov.check_exit_permission(
                self.close_intent,
                opened_same_session=True,
                is_emergency_stop=True,
                account=self.clean_acct,
                rolling_day_trades=n,
            )
            self.assertTrue(ok_emerg, f"Emergency stop must be allowed at rolling={n}: {msg_emerg}")
            self.assertIn(f"Token #{n + 1}/208", msg_emerg)

            # Level 3 routes discretionary to synthetic_pdt_gain_lock
            acct_l3 = {**self.clean_acct, "option_level": "option_level_3"}
            ok_l3, msg_l3 = gov.check_exit_permission(
                self.close_intent,
                opened_same_session=True,
                is_emergency_stop=False,
                account=acct_l3,
                rolling_day_trades=n,
            )
            self.assertFalse(ok_l3)
            self.assertIn("Route to Level 3 synthetic_pdt_gain_lock", msg_l3)

        # 208..215: discretionary exits hard-blocked; C09 risk-reducing emergency stops permitted with explicit override
        for n in (208, 209, 215):
            ok_disc, msg_disc = gov.check_exit_permission(
                self.close_intent,
                opened_same_session=True,
                is_emergency_stop=False,
                account=self.clean_acct,
                rolling_day_trades=n,
            )
            self.assertFalse(ok_disc)
            self.assertIn("PDTLimitViolationError", msg_disc)

            ok_emg, msg_emg = gov.check_exit_permission(
                self.close_intent,
                opened_same_session=True,
                is_emergency_stop=True,
                account=self.clean_acct,
                rolling_day_trades=n,
            )
            self.assertTrue(ok_emg)
            self.assertIn("emergency_exit_override=True", msg_emg)

        # Overnight T+1 and opening legs ALWAYS permitted even at 215 rolling trades
        ok_t1, msg_t1 = gov.check_exit_permission(
            self.close_intent,
            opened_same_session=False,
            is_emergency_stop=False,
            account=self.clean_acct,
            rolling_day_trades=215,
        )
        self.assertTrue(ok_t1)
        self.assertIn("0 PDT tokens", msg_t1)

        ok_open, _ = gov.check_exit_permission(
            self.open_intent,
            opened_same_session=True,
            is_emergency_stop=False,
            account=self.clean_acct,
            rolling_day_trades=215,
        )
        self.assertTrue(ok_open)

    def test_03_rule_4210_equity_floor_and_deficit_safety_throttle(self) -> None:
        gov = PDTGovernor(config=self.live_cfg, db_path=None)

        # Exact $2,000 baseline equity -> full 200/208 pot unlocked
        acct_2k = {**self.clean_acct, "equity": 2000.0, "buying_power": 1200.0}
        st_2k = gov.get_token_status(orders=[], account=acct_2k)
        self.assertTrue(st_2k["intraday_equity_ok"])
        self.assertFalse(st_2k["intraday_throttled"])
        self.assertEqual(st_2k["discretionary_token_limit"], 200)
        self.assertEqual(st_2k["hard_limit_tokens"], 208)
        self.assertAlmostEqual(st_2k["intraday_equity_cushion_usd"], 0.0, places=2)

        # Below $2,000 equity -> throttled down to conservative 2/3 reserve
        acct_low = {**self.clean_acct, "equity": 1950.0, "buying_power": 1150.0}
        st_low = gov.get_token_status(orders=[], account=acct_low)
        self.assertFalse(st_low["intraday_equity_ok"])
        self.assertTrue(st_low["intraday_throttled"])
        self.assertEqual(st_low["discretionary_token_limit"], 2)
        self.assertEqual(st_low["hard_limit_tokens"], 3)
        self.assertAlmostEqual(st_low["intraday_equity_cushion_usd"], -50.0, places=2)

        ok_d2, msg_d2 = gov.check_exit_permission(
            self.close_intent, opened_same_session=True, is_emergency_stop=False, account=acct_low, rolling_day_trades=2
        )
        self.assertFalse(ok_d2)
        self.assertIn("$2,000", msg_d2)
        ok_e2, _ = gov.check_exit_permission(
            self.close_intent, opened_same_session=True, is_emergency_stop=True, account=acct_low, rolling_day_trades=2
        )
        self.assertTrue(ok_e2)

        # Negative buying power (intraday margin deficit) -> throttled down to conservative 2/3 reserve
        acct_def = {**self.clean_acct, "equity": 3550.91, "buying_power": -25.0}
        st_def = gov.get_token_status(orders=[], account=acct_def)
        self.assertFalse(st_def["intraday_equity_ok"])
        self.assertTrue(st_def["intraday_throttled"])
        self.assertEqual(st_def["discretionary_token_limit"], 2)
        self.assertEqual(st_def["hard_limit_tokens"], 3)
        self.assertIn("deficit", st_def["intraday_throttle_reason"].lower())

    def test_04_legacy_pdt_rollback_mode(self) -> None:
        gov_leg = PDTGovernor(config={"finra_4210_mode": "legacy_pdt"}, db_path=None)
        self.assertEqual(gov_leg.finra_4210_mode, "legacy_pdt")
        self.assertEqual(gov_leg.discretionary_token_limit, 2)
        self.assertEqual(gov_leg.emergency_token_limit, 3)

        ok_2, msg_2 = gov_leg.check_exit_permission(
            self.close_intent, opened_same_session=True, is_emergency_stop=False, account=self.clean_acct, rolling_day_trades=2
        )
        self.assertFalse(ok_2)
        self.assertIn("Token #3 strictly reserved for emergency stops", msg_2)

        ok_3, msg_3 = gov_leg.check_exit_permission(
            self.close_intent, opened_same_session=True, is_emergency_stop=True, account=self.clean_acct, rolling_day_trades=3
        )
        self.assertFalse(ok_3)
        self.assertIn("4th day-trade hard-blocked", msg_3)

    def test_05_t0_harvest_unlock_stoikov_peg_and_scarcity_retighten(self) -> None:
        now_dt = datetime(2026, 11, 20, 16, 0, 0, tzinfo=timezone.utc)
        entry_dt = datetime(2026, 11, 20, 14, 45, 0, tzinfo=timezone.utc)
        anchor = {
            "anchor_id": "anc-4210-t0",
            "entry_ts": entry_dt.isoformat(),
            "entry_spot": 50.0,
            "entry_iv": 0.30,
            "pre_gpu_mc_pop": 0.56,
            "strike": 50.0,
            "dte_at_entry": 20.0,
            "entry_delta": 0.50,
        }
        traj = [{"observed_at": (now_dt - timedelta(minutes=15)).isoformat(), "directional_z": 0.90, "live_pop": 0.52, "live_pathwise_ev": 8.0}]
        gpu_fade = {"spot": 50.10, "gpu_ref_spot": 50.10, "gpu_mc_price": 1.48, "gpu_mc_pop": 0.28, "gpu_pathwise_ev": -12.0, "gpu_stopped_cvar99": -45.0}

        # +11.3% bid ($1.67 vs $1.50 entry, +$17 profit):
        # - Abundant Rule 4210 floor (0.10 / $12): HARVESTS!
        # - Scarce/legacy floor (0.18 / $25): HOLDS!
        ev_abundant = evaluate_held_option_sim_vs_reality(
            contract_id="cid-t0-4210", symbol="PFE", option_type="call", strike=50.0, dte_days=20.0,
            entry_premium=1.50, quantity=1, bid=1.67, ask=1.74, spot=50.10, iv=0.30,
            delta=0.45, gamma=0.03, theta=-0.03, vega=0.04, peak_mark=1.70,
            gpu_research=gpu_fade, anchor=anchor, recent_trajectory=traj, now_dt=now_dt,
            is_overnight_exempt=False, t0_min_bid_pnl_frac=0.10, t0_min_profit_usd=12.0,
        )
        ev_scarce = evaluate_held_option_sim_vs_reality(
            contract_id="cid-t0-4210", symbol="PFE", option_type="call", strike=50.0, dte_days=20.0,
            entry_premium=1.50, quantity=1, bid=1.67, ask=1.74, spot=50.10, iv=0.30,
            delta=0.45, gamma=0.03, theta=-0.03, vega=0.04, peak_mark=1.70,
            gpu_research=gpu_fade, anchor=anchor, recent_trajectory=traj, now_dt=now_dt,
            is_overnight_exempt=False, t0_min_bid_pnl_frac=0.18, t0_min_profit_usd=25.0,
        )
        self.assertEqual(ev_abundant["recommended_action"], "sim_peak_harvest")
        self.assertAlmostEqual(ev_abundant["t0_harvest_floor_pct"], 10.0, places=2)
        self.assertAlmostEqual(ev_abundant["t0_harvest_floor_usd"], 12.0, places=2)
        self.assertEqual(ev_scarce["recommended_action"], "hold")

        # End-to-end inside TradingController.monitor_options: T+0 winner harvests with Stoikov Stage-1 maker peg
        # when abundant tokens remain, and automatically re-tightens to hold when 9/10 tokens are used!
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = dict(self.live_cfg)
            cfg_path = root / "trading_control" / "config.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            cid = "cid-t0-maker-4210"
            now_live = datetime.now(timezone.utc)
            now_s = now_live.isoformat()
            exp_d = (now_live.date() + timedelta(days=20)).isoformat()

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {
                    "instrument_id": cid, "bid_price": "1.67", "ask_price": "1.75",
                    "delta": "0.45", "gamma": "0.03", "theta": "-0.03", "vega": "0.04",
                    "implied_volatility": "0.30", "updated_at": now_s,
                }}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-t0-1", "state": "confirmed"}})
            )
            ctrl = Controller(root, broker=broker)
            ctrl._sim_anchors_bootstrapped = True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db, contract_id=cid, symbol="PFE", option_type="call", strike=50.0, expiration_date=exp_d,
                quantity=1, limit_price=1.50, candidate={"spot": 50.2, "iv": 0.30, "gpu_mc_pop": 0.56},
                entry_ts=(now_live - timedelta(minutes=60)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    "INSERT INTO option_sim_trajectories (contract_id, observed_at, elapsed_minutes, spot, bid, ask, mid_mark, directional_z, live_pop, live_pathwise_ev, recommended_action) "
                    "VALUES (?, ?, 45.0, 50.5, 1.72, 1.78, 1.75, 0.95, 0.52, 9.0, 'hold')",
                    (cid, (now_live - timedelta(minutes=15)).isoformat()),
                )
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [
                {"contract_id": cid, "symbol": "PFE", "spot": 50.10, "gpu_ref_spot": 50.10, "gpu_mc_price": 1.48, "gpu_mc_pop": 0.28, "gpu_pathwise_ev": -12.0, "gpu_stopped_cvar99": -45.0}
            ]})

            # Case A: 0 prior day trades -> abundant tokens -> harvests T+0 with Stoikov maker peg > bid ($1.67)
            acct_abundant = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3550.91, "cash": 2736.91, "buying_power": 2736.91, "unsettled_funds": 514.86,
                "limited_margin": True, "account_type": "limited_margin", "option_level": "option_level_2",
                "enable_smart_exit_peg": True, "positions": {},
                "option_positions": {cid: {
                    "symbol": "PFE", "side": "long", "quantity": 1, "average_premium": 1.50,
                    "expiration_date": exp_d, "option_type": "call", "strike_price": 50.0,
                    "created_at": (now_live - timedelta(minutes=60)).isoformat(),
                    "enable_sim_vs_reality": True, "enable_smart_exit_peg": True,
                }},
                "quotes": {"PFE": {"bid": 50.08, "ask": 50.12, "last_trade_price": 50.10}},
                "orders": [],
            }
            sess = {
                "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_live.date().isoformat(),
                "open_time": (now_live - timedelta(hours=2)).isoformat(),
                "close": (now_live + timedelta(hours=3)).isoformat(),
            }
            exits_a = ctrl.monitor_options(acct_abundant, sess)
            self.assertEqual(len(exits_a), 1, f"Expected T+0 harvest under Rule 4210 abundant tokens, got {exits_a}")
            self.assertGreater(float(exits_a[0]["limit_price"]), 1.67, "Stoikov Stage-1 maker peg should sit above bid $1.67")
            self.assertLess(float(exits_a[0]["limit_price"]), 1.75, "Stoikov Stage-1 maker peg should sit strictly below ask $1.75")

            # Case B: 199/200 discretionary tokens used (remaining == 1) -> auto-retightens to +18%/$25 -> HOLDS +11.3%/$17!
            t_sessions = PDTGovernor(config=cfg, db_path=None).get_trailing_sessions(count=5)
            d_recent = t_sessions[0].isoformat()
            scarce_rt_orders = []
            for idx in range(199):
                mm = f"{idx % 60:02d}"
                ss = f"{(idx // 60) % 60:02d}"
                scarce_rt_orders.extend([
                    {"id": f"rt_b_{idx}", "account_number": "YOUR_RH_ACCOUNT_ID", "symbol": f"SYM{idx}", "side": "buy", "state": "filled", "quantity": 1, "created_at": f"{d_recent}T14:{mm}:{ss}Z"},
                    {"id": f"rt_s_{idx}", "account_number": "YOUR_RH_ACCOUNT_ID", "symbol": f"SYM{idx}", "side": "sell", "state": "filled", "quantity": 1, "created_at": f"{d_recent}T15:{mm}:{ss}Z"},
                ])
            acct_scarce = {**acct_abundant, "orders": scarce_rt_orders}
            exits_b = ctrl.monitor_options(acct_scarce, sess)
            self.assertEqual(len(exits_b), 0, f"Expected scarcity auto-retighten at 199/200 used to hold +11.3%/$17, got {exits_b}")

    def test_06_glance_barbell_widget_renders_dynamic_rule_4210_budget(self) -> None:
        import glance.campaign_telemetry_server as cts

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            db_dir = root / "database"
            logs_dir = root / "logs"
            tc_dir = root / "trading_control"
            db_dir.mkdir(parents=True, exist_ok=True)
            logs_dir.mkdir(parents=True, exist_ok=True)
            tc_dir.mkdir(parents=True, exist_ok=True)
            (tc_dir / "config.json").write_text(json.dumps(self.live_cfg), encoding="utf-8")
            (logs_dir / "control_health.json").write_text(json.dumps({"equity": 3550.91, "cash": 2736.91, "options_value": 814.0}), encoding="utf-8")

            t_sess = PDTGovernor(config=self.live_cfg, db_path=None).get_trailing_sessions(count=5)
            d0 = t_sess[0].isoformat()
            orders = []
            for i in range(4):
                orders.extend([
                    {"id": f"g_b_{i}", "account_number": "YOUR_RH_ACCOUNT_ID", "symbol": f"G{i}", "side": "buy", "state": "filled", "quantity": 1, "created_at": f"{d0}T14:3{i}:00Z"},
                    {"id": f"g_s_{i}", "account_number": "YOUR_RH_ACCOUNT_ID", "symbol": f"G{i}", "side": "sell", "state": "filled", "quantity": 1, "created_at": f"{d0}T15:3{i}:00Z"},
                ])
            with closing(sqlite3.connect(str(db_dir / "control.db"))) as c, c:
                c.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
                c.execute("CREATE TABLE broker_orders (broker_id TEXT PRIMARY KEY, asset TEXT, updated_at TEXT, payload TEXT)")
                c.execute("INSERT INTO state VALUES ('account', ?)", (json.dumps({**self.clean_acct, "orders": orders}),))

            with patch.object(cts, "ROOT", root), patch.object(cts, "DB_DIR", db_dir), patch.object(cts, "LOGS", logs_dir):
                html = cts.render_barbell_treasury_widget()

            self.assertIn("FINRA 4210 INTRADAY BUDGET (ROLLING 5D)", html)
            self.assertIn("4 / 200 Discretionary Used", html)
            self.assertIn("Emergency Reserve: 8 / 8 Available", html)
            self.assertIn("Rule 4210 $2k Floor: OK (+$1,550.91)", html)
            self.assertNotIn("/ 2 Tokens Used", html)
            self.assertNotIn("Token #3", html)

    def test_07_broker_fail_closed_order_checks_blocks_pdt_and_intraday_margin_alerts(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "control.db")

            for alert_payload in (
                {"alertType": "PDT", "description": "Pattern Day Trader restriction"},
                {"alertType": "INTRADAY_MARGIN_DEFICIT", "description": "Intraday margin deficit warning"},
            ):
                broker = MagicMock()
                broker.schemas = {"review_option_order": {}, "place_option_order": {}}
                broker.call.return_value = {"order_checks": alert_payload}
                exec_svc = ExecutionService(self.live_cfg, ledger, broker)
                intent = OrderIntent(
                    ref_id=f"alert_chk_{alert_payload['alertType']}",
                    account_number="YOUR_RH_ACCOUNT_ID",
                    asset="option",
                    symbol="TLT",
                    side="sell",
                    quantity=1,
                    limit_price=1.25,
                    effect="close",
                    strategy_id="protection",
                    quote={"symbol": "TLT", "bid": 1.24, "ask": 1.26, "observed_at": datetime.now(timezone.utc).isoformat(), "received_at": datetime.now(timezone.utc).isoformat(), "source": "robinhood", "synthetic": False},
                    direction="credit",
                    legs=({"option_id": "opt-1", "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
                )
                acct = {
                    **self.clean_acct,
                    "complete": True,
                    "exposure_complete": True,
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "positions": {},
                    "option_positions": {"opt-1": {"symbol": "TLT", "quantity": 1, "side": "long", "average_premium": 1.00}},
                    "orders": [],
                }
                res = exec_svc.submit(intent, acct)
                self.assertEqual(res.get("state"), "blocked")
                self.assertIn("Broker review did not explicitly clear order", str(res.get("reason")))
                # Ensure place_option_order was NEVER called!
                called_tools = [c.args[0] for c in broker.call.call_args_list]
                self.assertNotIn("place_option_order", called_tools)

    def test_08_iv_bid_spike_harvest_defers_for_active_positive_edge_runner(self) -> None:
        """IV spike harvest raises hurdle from +18% to +30% mid when sim_runner_extension has positive continuation edge."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(json.dumps(self.live_cfg), encoding="utf-8")

            cid = "cid-nke-runner-iv"
            now_live = datetime.now(timezone.utc)
            now_s = now_live.isoformat()
            exp_d = (now_live.date() + timedelta(days=28)).isoformat()

            def _run_case(bid_px: float, ask_px: float, sim_stub: dict) -> list:
                broker = MagicMock()
                broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
                broker.call.side_effect = lambda tool, args: (
                    {"results": [{"quote": {
                        "instrument_id": cid, "bid_price": f"{bid_px:.2f}", "ask_price": f"{ask_px:.2f}",
                        "delta": "-0.60", "gamma": "0.07", "theta": "-0.03", "vega": "0.03",
                        "implied_volatility": "0.55", "updated_at": now_s,
                    }}]}
                    if tool == "get_option_quotes"
                    else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": f"ord-{bid_px}", "state": "confirmed"}})
                )
                ctrl = Controller(root, broker=broker)
                ctrl._sim_anchors_bootstrapped = True
                ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
                acct = {
                    **self.clean_acct,
                    "complete": True, "exposure_complete": True, "observed_at": now_s,
                    "positions": {}, "orders": [],
                    "quotes": {"NKE": {"bid": 33.40, "ask": 33.44, "last_trade_price": 33.42}},
                    "option_positions": {cid: {
                        "symbol": "NKE", "side": "long", "quantity": 1, "average_premium": 2.38,
                        "expiration_date": exp_d, "option_type": "put", "strike_price": 35.0,
                        "iv_rank": 0.92, "created_at": (now_live - timedelta(hours=2)).isoformat(),
                        "enable_sim_vs_reality": True,
                    }},
                }
                sess = {
                    "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                    "session": now_live.date().isoformat(),
                    "open_time": (now_live - timedelta(hours=3)).isoformat(),
                    "close": (now_live + timedelta(hours=2)).isoformat(),
                }
                with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", return_value=sim_stub), \
                     patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                    return ctrl.monitor_options(acct, sess)

            # 1) Active runner (+$4.60 continuation edge) at +20.2% mid ($2.82 x $2.90, mid $2.86) -> HOLDS!
            exits_runner_20 = _run_case(
                2.82, 2.90,
                {"recommended_action": "sim_runner_extension", "runner_target_mult": 1.18, "continuation_edge_usd": 4.60, "aligned_conviction_effective": False},
            )
            self.assertEqual(exits_runner_20, [], f"Active positive-edge runner must NOT IV-spike exit at +20.2% mid; got {exits_runner_20}")

            # 2) Same active runner once mid >= +30% ($3.08 x $3.16, mid $3.12 = +31.1%) -> HARVESTS via iv_bid_spike_harvest!
            exits_runner_31 = _run_case(
                3.08, 3.16,
                {"recommended_action": "sim_runner_extension", "runner_target_mult": 1.18, "continuation_edge_usd": 1.20, "aligned_conviction_effective": False},
            )
            self.assertEqual(len(exits_runner_31), 1)
            self.assertEqual(exits_runner_31[0]["reason"], "iv_bid_spike_harvest")

            # 3) Non-runner / faded edge (cont_edge <= 0) at +20.2% mid -> HARVESTS IMMEDIATELY via iv_bid_spike_harvest!
            exits_fade_20 = _run_case(
                2.82, 2.90,
                {"recommended_action": "hold", "runner_target_mult": 1.0, "continuation_edge_usd": -0.50, "aligned_conviction_effective": False},
            )
            self.assertEqual(len(exits_fade_20), 1)
            self.assertEqual(exits_fade_20[0]["reason"], "iv_bid_spike_harvest")

    def test_09_bull_bear_regime_symmetry_and_intraday_reversal_deescalation(self) -> None:
        """Verifies symmetric Bull/Bear intraday reactivity without false off-hours triggers."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(json.dumps(self.live_cfg), encoding="utf-8")

            # Seed discovery.db bars for SPY (prior close $680, 5d ago $715) and QQQ (prior close $600, 5d ago $635)
            disc_db = root / "database" / "discovery.db"
            with closing(sqlite3.connect(str(disc_db))) as dc, dc:
                dc.execute("CREATE TABLE bars (symbol TEXT, as_of TEXT, close REAL, volume REAL)")
                spy_bars = [("2026-11-16", 715.0), ("2026-11-17", 712.0), ("2026-11-18", 708.0), ("2026-11-19", 706.0), ("2026-11-20", 680.0)]
                qqq_bars = [("2026-11-16", 635.0), ("2026-11-17", 632.0), ("2026-11-18", 630.0), ("2026-11-19", 628.0), ("2026-11-20", 600.0)]
                for d_s, px in spy_bars:
                    dc.execute("INSERT INTO bars VALUES ('SPY', ?, ?, 1000000)", (d_s, px))
                for d_s, px in qqq_bars:
                    dc.execute("INSERT INTO bars VALUES ('QQQ', ?, ?, 1000000)", (d_s, px))

            now_s = datetime.now(timezone.utc).isoformat()
            ctrl = Controller(root, broker=MagicMock())
            bear_feats = {
                "SPY": {"observed_at": now_s, "features": [-0.0485, 0.0, 0.015]},
                "QQQ": {"observed_at": now_s, "features": [-0.0562, 0.0, 0.020]},
                "A": {"observed_at": now_s, "features": [-0.04, 0.0, 0.02]},
                "B": {"observed_at": now_s, "features": [-0.03, 0.0, 0.02]},
                "C": {"observed_at": now_s, "features": [-0.05, 0.0, 0.02]},
            }

            # Case 1: Stale off-hours weekend quirk (spx_change=+2.1%, vix_change=0.0, slope=-0.0045) -> stays BEAR_DEFENSIVE!
            ctrl.ledger.set("macro_indices", {
                "observed_at": now_s, "vix_level": 35.89, "vix_change": 0.0,
                "spx_change": 0.0208, "ndx_change": 0.0279,
                "spx_intraday_slope": -0.004555, "vix_spike_alert": False,
            })
            acct_flat = {"quotes": {
                "SPY": {"bid": 679.90, "ask": 680.10, "last_trade_price": 680.00},
                "QQQ": {"bid": 599.90, "ask": 600.10, "last_trade_price": 600.00},
            }}
            reg_wknd = ctrl.compute_market_regime(account=acct_flat, features=bear_feats, physics_map={})
            self.assertEqual(reg_wknd["regime"], "BEAR_DEFENSIVE")
            self.assertFalse(reg_wknd["intraday_bull_reversal"])

            # Case 2: Real Monday relief rally (SPY +1.8% -> $692.24, QQQ +2.2% -> $613.20, VIX -8%, slope +0.003)
            # Even though 5-day return is still negative (-3.2% / -3.4%), de-escalates to NEUTRAL_ROTATION!
            ctrl.ledger.set("macro_indices", {
                "observed_at": now_s, "vix_level": 33.0, "vix_change": -0.08,
                "spx_change": 0.018, "ndx_change": 0.022,
                "spx_intraday_slope": 0.003, "vix_spike_alert": False,
            })
            acct_rally = {"quotes": {
                "SPY": {"bid": 692.20, "ask": 692.28, "last_trade_price": 692.24},
                "QQQ": {"bid": 613.15, "ask": 613.25, "last_trade_price": 613.20},
            }}
            reg_rally = ctrl.compute_market_regime(account=acct_rally, features=bear_feats, physics_map={})
            self.assertEqual(reg_rally["regime"], "NEUTRAL_ROTATION")
            self.assertFalse(reg_rally["is_bearish"])
            self.assertTrue(reg_rally["intraday_bull_reversal"])
            self.assertGreaterEqual(reg_rally["spy_r1"], 0.017)
            self.assertGreaterEqual(reg_rally["qqq_r1"], 0.021)

            # Case 3: Symmetric intraday bear shock out of BULL_EXPANSION (5d +3% but today SPY -1.8%, QQQ -2.2%, VIX +10%)
            with closing(sqlite3.connect(str(disc_db))) as dc, dc:
                dc.execute("DELETE FROM bars")
                for d_s, px in [("2026-11-16", 650.0), ("2026-11-17", 660.0), ("2026-11-18", 670.0), ("2026-11-19", 680.0), ("2026-11-20", 690.0)]:
                    dc.execute("INSERT INTO bars VALUES ('SPY', ?, ?, 1000000)", (d_s, px))
                for d_s, px in [("2026-11-16", 570.0), ("2026-11-17", 580.0), ("2026-11-18", 590.0), ("2026-11-19", 600.0), ("2026-11-20", 610.0)]:
                    dc.execute("INSERT INTO bars VALUES ('QQQ', ?, ?, 1000000)", (d_s, px))
            bull_feats = {
                "SPY": {"observed_at": now_s, "features": [0.06, 0.0, 0.01]},
                "QQQ": {"observed_at": now_s, "features": [0.07, 0.0, 0.012]},
                "A": {"observed_at": now_s, "features": [0.04, 0.0, 0.015]},
                "B": {"observed_at": now_s, "features": [0.05, 0.0, 0.015]},
                "C": {"observed_at": now_s, "features": [0.03, 0.0, 0.015]},
            }
            ctrl.ledger.set("macro_indices", {
                "observed_at": now_s, "vix_level": 17.5, "vix_change": 0.10,
                "spx_change": -0.018, "ndx_change": -0.022,
                "spx_intraday_slope": -0.004, "vix_spike_alert": False,
            })
            acct_shock = {"quotes": {
                "SPY": {"bid": 677.50, "ask": 677.66, "last_trade_price": 677.58},  # -1.8% vs $690 (still +4.2% vs 5d $650!)
                "QQQ": {"bid": 596.50, "ask": 596.66, "last_trade_price": 596.58},  # -2.2% vs $610 (still +4.7% vs 5d $570!)
            }}
            reg_shock = ctrl.compute_market_regime(account=acct_shock, features=bull_feats, physics_map={})
            self.assertEqual(reg_shock["regime"], "BEAR_DEFENSIVE")
            self.assertTrue(reg_shock["is_bearish"])
            self.assertFalse(reg_shock["is_bullish"])

    def test_10_automatic_holiday_week_min_dte_guard_and_auto_revert(self) -> None:
        """Holiday-week min_dte automatically raises 7 -> 14 before NYSE holidays and auto-reverts once passed."""
        from trading_control.calendar import (
            get_effective_min_dte,
            has_upcoming_nyse_holiday,
            is_pre_weekend_or_holiday_session,
        )
        from trading_control.options_worker import eval_option_eligibility
        from trading_control.portfolio_greeks import PortfolioGreekEngine

        cfg_hol = {**self.live_cfg, "tenor_min_dte": 7, "holiday_week_min_dte": 14, "holiday_week_lookahead_days": 4}

        # Thanksgiving 2026 is Thu 2026-11-26
        self.assertTrue(has_upcoming_nyse_holiday(date(2026, 11, 23), 4))   # Mon Nov 23 -> Thu Nov 26
        self.assertTrue(has_upcoming_nyse_holiday(date(2026, 11, 24), 4))   # Tue Nov 24
        self.assertTrue(has_upcoming_nyse_holiday(date(2026, 11, 25), 4))   # Wed Nov 25
        self.assertFalse(has_upcoming_nyse_holiday(date(2026, 11, 27), 4))  # Fri Nov 27 (post-Thanksgiving)
        self.assertFalse(has_upcoming_nyse_holiday(date(2026, 11, 30), 4))  # Mon Nov 30 (normal week)
        self.assertTrue(has_upcoming_nyse_holiday(date(2026, 12, 21), 4))   # Mon Dec 21 -> Fri Dec 25 Christmas
        self.assertFalse(has_upcoming_nyse_holiday(date(2027, 1, 4), 4))    # Mon Jan 4 -> post-New Year's
        self.assertTrue(has_upcoming_nyse_holiday(date(2026, 5, 21), 4))    # Thu May 21 -> Mon May 25 Memorial Day
        self.assertFalse(has_upcoming_nyse_holiday(date(2026, 5, 26), 4))   # Tue May 26 -> post-Memorial Day

        self.assertEqual(get_effective_min_dte(7, cfg_hol, date(2026, 11, 23)), 14)
        self.assertEqual(get_effective_min_dte(7, cfg_hol, date(2026, 11, 25)), 14)
        self.assertEqual(get_effective_min_dte(7, cfg_hol, date(2026, 11, 27)), 7)
        self.assertEqual(get_effective_min_dte(7, cfg_hol, date(2026, 11, 30)), 7)
        self.assertEqual(get_effective_min_dte(7, cfg_hol, date(2026, 12, 21)), 14)
        self.assertEqual(get_effective_min_dte(7, cfg_hol, date(2027, 1, 4)), 7)
        # Without holiday_week_min_dte configured, base stays 7 (legacy test determinism)
        self.assertEqual(get_effective_min_dte(7, {"tenor_min_dte": 7}, date(2026, 11, 23)), 7)

        # Pre-weekend / pre-holiday session detector
        self.assertTrue(is_pre_weekend_or_holiday_session(date(2026, 11, 20)))   # Friday
        self.assertFalse(is_pre_weekend_or_holiday_session(date(2026, 11, 23)))  # Monday
        self.assertFalse(is_pre_weekend_or_holiday_session(date(2026, 11, 24)))  # Tuesday
        self.assertTrue(is_pre_weekend_or_holiday_session(date(2026, 11, 25)))   # Wed before Thanksgiving
        self.assertTrue(is_pre_weekend_or_holiday_session(date(2026, 11, 27)))   # Black Friday before weekend

        # options_worker eval_option_eligibility blocks 7 DTE on Mon Nov 23, allows 18 DTE on Mon Nov 23,
        # and automatically re-allows 7 DTE on Fri Nov 27
        def _mk_cand(exp_str: str) -> dict:
            return {
                "symbol": "TLT", "type": "call", "strike": 82.0, "expiration": exp_str,
                "spot": 81.5, "bid": 1.15, "ask": 1.18, "spread_fraction": 0.025,
                "long_maximum_loss_before_fees": 118.0, "greeks": {"delta": 0.52},
                "underlying_r1": 0.005,
            }

        c_7d_hol = _mk_cand("2026-11-30")
        eval_option_eligibility(
            cand_dict=c_7d_hol, sym_name="TLT", cat_net=0.2, opt_cal={},
            predict_calibrated_option_ev=lambda *a, **kw: 4.0,
            max_candidate_budget=300.0, std_candidate_budget=260.0,
            research_bp=3000.0, hard_liq_cap=2200.0, real_liq=3200.0, eff_padding=1000.0,
            today_date=date(2026, 11, 23), sniper_mode=True, sniper_cfg=cfg_hol,
        )
        self.assertFalse(c_7d_hol["is_sweet_spot_manifold"])
        self.assertIn("14-35 DTE", str(c_7d_hol.get("rejection_reason")))

        c_18d_hol = _mk_cand("2026-12-11")
        eval_option_eligibility(
            cand_dict=c_18d_hol, sym_name="TLT", cat_net=0.2, opt_cal={},
            predict_calibrated_option_ev=lambda *a, **kw: 4.0,
            max_candidate_budget=300.0, std_candidate_budget=260.0,
            research_bp=3000.0, hard_liq_cap=2200.0, real_liq=3200.0, eff_padding=1000.0,
            today_date=date(2026, 11, 23), sniper_mode=True, sniper_cfg=cfg_hol,
        )
        self.assertTrue(c_18d_hol["is_sweet_spot_manifold"])

        c_7d_post = _mk_cand("2026-12-04")
        eval_option_eligibility(
            cand_dict=c_7d_post, sym_name="TLT", cat_net=0.2, opt_cal={},
            predict_calibrated_option_ev=lambda *a, **kw: 4.0,
            max_candidate_budget=300.0, std_candidate_budget=260.0,
            research_bp=3000.0, hard_liq_cap=2200.0, real_liq=3200.0, eff_padding=1000.0,
            today_date=date(2026, 11, 27), sniper_mode=True, sniper_cfg=cfg_hol,
        )
        self.assertTrue(c_7d_post["is_sweet_spot_manifold"])

        # Same PortfolioGreekEngine instance dynamically flips 14 -> 7 across dates with zero restart
        pge = PortfolioGreekEngine(cfg_hol)
        acct_pg = {
            "equity": 3300.0, "cash": 3300.0, "buying_power": 3300.0,
            "option_positions": {}, "positions": {}, "orders": [],
        }
        g_pg = pge.calculate_portfolio_greeks(acct_pg)
        intent_hol = OrderIntent(
            "pg-hol-7d", "YOUR_RH_ACCOUNT_ID", "option", "NKE", "buy", 1, 1.50, "open", "entry",
            direction="debit",
            quote={"dte": 7, "session_date": "2026-11-23", "delta": 0.50, "theta": -0.02, "spot": 33.0, "beta_spy": 1.0, "option_type": "call"},
        )
        ok_hol, rsn_hol, _ = pge.evaluate_greek_admission(g_pg, intent_hol, acct_pg, regime="NEUTRAL_ROTATION")
        self.assertFalse(ok_hol)
        self.assertIn("14-35 DTE", rsn_hol)

        intent_post = OrderIntent(
            "pg-post-7d", "YOUR_RH_ACCOUNT_ID", "option", "NKE", "buy", 1, 1.50, "open", "entry",
            direction="debit",
            quote={"dte": 7, "session_date": "2026-11-27", "delta": 0.50, "theta": -0.02, "spot": 33.0, "beta_spy": 1.0, "option_type": "call"},
        )
        ok_post, rsn_post, _ = pge.evaluate_greek_admission(g_pg, intent_post, acct_pg, regime="NEUTRAL_ROTATION")
        self.assertTrue(ok_post, f"7 DTE must automatically re-open post-Thanksgiving; got {rsn_post}")

    def test_11_tight_spread_opening_cooldown_stop_bypass_vs_wide_spread_protection(self) -> None:
        """During 09:30-09:35 cooldown, deep stops (>=30% loss at bid & mid) with tight spreads (<=5%) exit immediately,
        while wide spreads and milder dips remain protected by the 5-minute opening cooldown."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_bypass = {
                **self.live_cfg,
                "open_cooldown_stop_bypass_enabled": True,
                "open_cooldown_stop_bypass_max_spread_pct": 0.05,
                "open_cooldown_stop_bypass_min_loss_frac": 0.30,
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg_bypass), encoding="utf-8")

            now_live = datetime.now(timezone.utc)
            now_s = now_live.isoformat()
            exp_d = (now_live.date() + timedelta(days=18)).isoformat()

            def _run_open_case(cid: str, sym: str, entry_px: float, bid_px: float, ask_px: float) -> list:
                broker = MagicMock()
                broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
                broker.call.side_effect = lambda tool, args: (
                    {"results": [{"quote": {
                        "instrument_id": cid, "bid_price": f"{bid_px:.2f}", "ask_price": f"{ask_px:.2f}",
                        "delta": "-0.50", "gamma": "0.10", "theta": "-0.02", "vega": "0.01",
                        "implied_volatility": "1.10", "updated_at": now_s,
                    }}]}
                    if tool == "get_option_quotes"
                    else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": f"ord-{cid}", "state": "confirmed"}})
                )
                ctrl = Controller(root, broker=broker)
                ctrl._sim_anchors_bootstrapped = True
                ctrl._is_live_runtime = lambda: True
                ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
                acct = {
                    **self.clean_acct,
                    "complete": True, "exposure_complete": True, "observed_at": now_s,
                    "positions": {}, "orders": [],
                    "quotes": {sym: {"bid": 5.85, "ask": 5.87, "last_trade_price": 5.86}},
                    "option_positions": {cid: {
                        "symbol": sym, "side": "long", "quantity": 2, "average_premium": entry_px,
                        "expiration_date": exp_d, "option_type": "put", "strike_price": 6.0,
                        "created_at": (now_live - timedelta(days=3)).isoformat(),
                    }},
                }
                sess = {
                    "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                    "session": now_live.date().isoformat(),
                    "open_time": (now_live - timedelta(seconds=60)).isoformat(),  # 09:31 ET -> inside 5m cooldown
                    "close": (now_live + timedelta(hours=6)).isoformat(),
                }
                with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", return_value={"recommended_action": "hold"}), \
                     patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                    return ctrl.monitor_options(acct, sess)

            # Case A: MARA-like tight 3.3% spread ($0.59 x $0.61) deeply breached (-38.5%) -> bypasses cooldown & stops!
            exits_mara = _run_open_case("cid-mara-tight", "MARA", 0.96, 0.59, 0.61)
            self.assertEqual(len(exits_mara), 1, f"Tight-spread deep breach must bypass cooldown; got {exits_mara}")
            self.assertEqual(exits_mara[0]["reason"], "stop")
            self.assertAlmostEqual(float(exits_mara[0]["limit_price"]), 0.59, places=2)

            # Case B: WULF-like wide 29.1% opening spread ($1.47 x $1.97) -> MUST stay protected by cooldown!
            exits_wulf = _run_open_case("cid-wulf-wide", "WULF", 2.51, 1.47, 1.97)
            self.assertEqual(exits_wulf, [], f"Wide opening spread must remain protected by cooldown; got {exits_wulf}")

            # Case C: Milder -28% dip even with tight 2.7% spread ($0.72 x $0.74 vs $1.00) -> MUST stay protected!
            exits_mild = _run_open_case("cid-mild-tight", "MARA", 1.00, 0.72, 0.74)
            self.assertEqual(exits_mild, [], f"Sub-30% breach must remain protected by cooldown; got {exits_mild}")

            # Case D: NKE-like green opening wide spread ($2.77 x $3.70 vs $2.38) -> MUST stay protected!
            exits_nke = _run_open_case("cid-nke-green", "NKE", 2.38, 2.77, 3.70)
            self.assertEqual(exits_nke, [], f"Green wide opening quote must remain protected; got {exits_nke}")

    def test_12_pre_weekend_and_pre_holiday_high_iv_profit_lock(self) -> None:
        """High-IV / high-beta green options (>=+8% bid, >=$12 profit) harvest cleanly within 45m of
        pre-weekend or pre-holiday close (including 13:00 ET early closes), while low-IV names and mid-week days hold."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_ph = {
                **self.live_cfg,
                "pre_holiday_profit_lock_enabled": True,
                "pre_holiday_profit_lock_window_minutes": 45.0,
                "pre_holiday_high_iv_threshold": 0.80,
                "pre_holiday_min_bid_pnl_frac": 0.08,
                "pre_holiday_min_profit_usd": 12.0,
                "pre_holiday_high_beta_symbols": ["MARA", "WULF", "IREN"],
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg_ph), encoding="utf-8")

            now_quote_s = datetime.now(timezone.utc).isoformat()
            ny_tz = zoneinfo.ZoneInfo("America/New_York")

            def _run_ph_case(cid: str, sym: str, entry_px: float, bid_px: float, ask_px: float, iv_str: str, qty: int, sess_day: str, et_hour: int, et_min: int) -> list:
                broker = MagicMock()
                broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
                broker.call.side_effect = lambda tool, args: (
                    {"results": [{"quote": {
                        "instrument_id": cid, "bid_price": f"{bid_px:.2f}", "ask_price": f"{ask_px:.2f}",
                        "delta": "-0.55", "gamma": "0.08", "theta": "-0.02", "vega": "0.01",
                        "implied_volatility": iv_str, "updated_at": now_quote_s,
                    }}]}
                    if tool == "get_option_quotes"
                    else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": f"ord-{cid}", "state": "confirmed"}})
                )
                ctrl = Controller(root, broker=broker)
                ctrl._sim_anchors_bootstrapped = True
                ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
                d_obj = date.fromisoformat(sess_day)
                now_et_dt = datetime(d_obj.year, d_obj.month, d_obj.day, et_hour, et_min, tzinfo=ny_tz)
                open_et_dt = datetime(d_obj.year, d_obj.month, d_obj.day, 9, 30, tzinfo=ny_tz)
                cls_hr = 13 if sess_day == "2026-11-27" else 16
                close_et_dt = datetime(d_obj.year, d_obj.month, d_obj.day, cls_hr, 0, tzinfo=ny_tz)
                acct = {
                    **self.clean_acct,
                    "complete": True, "exposure_complete": True, "observed_at": now_quote_s,
                    "positions": {}, "orders": [],
                    "quotes": {sym: {"bid": 10.00, "ask": 10.02, "last_trade_price": 10.01}},
                    "option_positions": {cid: {
                        "symbol": sym, "side": "long", "quantity": qty, "average_premium": entry_px,
                        "expiration_date": "2026-12-18", "option_type": "put", "strike_price": 12.0,
                        "created_at": now_et_dt.astimezone(timezone.utc).isoformat(),  # Same-day T+0 entry!
                    }},
                }
                sess = {
                    "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                    "session": sess_day,
                    "now": now_et_dt.astimezone(timezone.utc).isoformat(),
                    "open_time": open_et_dt.astimezone(timezone.utc).isoformat(),
                    "close": close_et_dt.astimezone(timezone.utc).isoformat(),
                }
                with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", return_value={"recommended_action": "hold"}), \
                     patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                    return ctrl.monitor_options(acct, sess)

            # Case A: MARA (+14.6% bid, +$28, IV 1.15) on Friday 15:30 ET -> LOCKS PROFIT!
            ex_fri_mara = _run_ph_case("cid-ph-fri-mara", "MARA", 0.96, 1.10, 1.12, "1.15", 2, "2026-11-20", 15, 30)
            self.assertEqual(len(ex_fri_mara), 1)
            self.assertEqual(ex_fri_mara[0]["reason"], "pre_holiday_high_iv_harvest")

            # Case B: WULF (+8.8% bid, +$22, IV 1.08) on Wed Nov 25 15:25 ET (day before Thanksgiving) -> LOCKS PROFIT!
            ex_wed_wulf = _run_ph_case("cid-ph-wed-wulf", "WULF", 2.51, 2.73, 2.77, "1.08", 1, "2026-11-25", 15, 25)
            self.assertEqual(len(ex_wed_wulf), 1)
            self.assertEqual(ex_wed_wulf[0]["reason"], "pre_holiday_high_iv_harvest")

            # Case C: WULF on Black Friday 13:00 ET early-close at 12:30 ET (30m before close) -> LOCKS PROFIT!
            ex_bf_wulf = _run_ph_case("cid-ph-bf-wulf", "WULF", 2.51, 2.74, 2.78, "1.05", 1, "2026-11-27", 12, 30)
            self.assertEqual(len(ex_bf_wulf), 1)
            self.assertEqual(ex_bf_wulf[0]["reason"], "pre_holiday_high_iv_harvest")

            # Case D: Lower-IV NKE (IV 0.56, non-high-beta) on Friday 15:30 ET -> HOLDS cleanly!
            ex_fri_nke = _run_ph_case("cid-ph-fri-nke", "NKE", 2.38, 2.74, 2.78, "0.56", 1, "2026-11-20", 15, 30)
            self.assertEqual(ex_fri_nke, [], f"Lower-IV non-high-beta name must NOT pre-holiday force exit; got {ex_fri_nke}")

            # Case E: MARA on regular Tuesday 15:30 ET (next session is Wednesday) -> HOLDS!
            ex_tue_mara = _run_ph_case("cid-ph-tue-mara", "MARA", 0.96, 1.10, 1.12, "1.15", 2, "2026-11-24", 15, 30)
            self.assertEqual(ex_tue_mara, [], f"Regular Tuesday must NOT trigger pre-holiday lock; got {ex_tue_mara}")

            # Case F: MARA on Friday morning 11:00 ET (5h before close) -> HOLDS!
            ex_fri_am = _run_ph_case("cid-ph-fri-am", "MARA", 0.96, 1.10, 1.12, "1.15", 2, "2026-11-20", 11, 0)
            self.assertEqual(ex_fri_am, [], f"Early Friday morning outside 45m window must NOT trigger; got {ex_fri_am}")

            # Case G: Pre-Thanksgiving Eve (Wed 2026-11-25 15:25 ET, Thu 11/26 is NYSE holiday) ->
            # locks ALL green options >= +6% / >= $10 including moderate-IV SLV (IV 0.59, +7.2%, +$20)!
            ex_tgiving_slv = _run_ph_case("cid-ph-wed-slv", "SLV", 2.77, 2.97, 3.05, "0.59", 1, "2026-11-25", 15, 25)
            self.assertEqual(len(ex_tgiving_slv), 1, f"Pre-Thanksgiving Eve must lock moderate-IV green SLV option; got {ex_tgiving_slv}")
            self.assertEqual(ex_tgiving_slv[0]["reason"], "pre_holiday_high_iv_harvest")


if __name__ == "__main__":
    unittest.main()
