import json
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import options_live_runner
import trading_control.calendar as ctrl_calendar
from trading_control.accounting import risk_marks
from trading_control.calendar import (
    get_nyse_early_close_time,
    is_dtcc_settlement_holiday,
    is_nyse_holiday,
    market_session,
    next_dtcc_settlement_date,
)
from trading_control.service import Controller

NY_TZ = ZoneInfo("America/New_York")


class SotaHolidayAndMicrostructureTests(unittest.TestCase):
    def _make_controller(self, tmpdir: str) -> Controller:
        root = Path(tmpdir)
        (root / "database" / "research").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(parents=True, exist_ok=True)
        cfg = json.loads(
            (Path(__file__).resolve().parents[1] / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
        )
        cfg["concentrated_live_mode"] = True
        cfg["mode"] = "live"
        cfg["options_centric_mode"] = False
        cfg["equity_entries_enabled"] = True
        cfg["equity_unwind_mode"] = "none"
        cfg["equity_unwind_enabled"] = False
        cfg["high_score_equity_intraday_enabled"] = False
        (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        model_rel = cfg["models"]["momentum_baseline"]["model_path"]
        model_path = root / model_rel
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_doc = {
            "version": "sota_test_v1",
            "weights": [0.45, 0.35, -0.05],
            "mean": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "intercept": 0.55,
        }
        model_path.write_text(json.dumps(model_doc), encoding="utf-8")

        ctrl = Controller(root)
        from trading_control.discovery_store import DiscoveryStore
        DiscoveryStore(root / "database" / "discovery.db").set(
            "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
        )
        ctrl.ledger.register_model(
            "sota_test_v1",
            "production",
            {
                "walk_forward_mean": 0.028,
                "walk_forward_signals": 50,
                "conditional_net_return_by_symbol": {
                    "AAPL": 0.032,
                    "NVDA": 0.035,
                    "SYM_B": 0.030,
                },
            },
        )
        return ctrl

    def test_veterans_day_2026_nyse_open_and_dtcc_t2_settlement_rollover(self):
        # Wednesday, Nov 11, 2026 (Veterans Day): NYSE/Options OPEN, DTCC T+1 CLOSED
        vet_dt = datetime(2026, 11, 11, 10, 30, tzinfo=NY_TZ)
        self.assertFalse(is_nyse_holiday(date(2026, 11, 11)))
        self.assertTrue(is_dtcc_settlement_holiday(date(2026, 11, 11)))

        # Tuesday Nov 10 trades roll over Veterans Day to settle Thursday Nov 12 (T+2)
        self.assertEqual(next_dtcc_settlement_date(date(2026, 11, 10)), date(2026, 11, 12))
        # Wednesday Nov 11 trades also settle Thursday Nov 12 (T+1)
        self.assertEqual(next_dtcc_settlement_date(date(2026, 11, 11)), date(2026, 11, 12))

        sess = market_session(vet_dt, include_extended=True)
        self.assertTrue(sess["open"])
        self.assertFalse(sess["is_extended"])
        self.assertEqual(sess["market_hours"], "regular_hours")
        self.assertTrue(sess["is_settlement_holiday"])
        self.assertFalse(sess["is_early_close"])
        self.assertEqual(sess["next_settlement_date"], "2026-11-12")

        mock_dt = MagicMock(wraps=datetime)
        mock_dt.now.return_value = vet_dt
        with patch.object(options_live_runner, "datetime", mock_dt):
            self.assertTrue(options_live_runner.is_regular_market_hours())

    def test_thanksgiving_holiday_and_black_friday_1300_early_close_both_calendar_backends(self):
        # Thursday, Nov 26, 2026 (Thanksgiving): NYSE & Options regular session CLOSED; ATS is all_day_hours
        thx_dt = datetime(2026, 11, 26, 11, 0, tzinfo=NY_TZ)
        self.assertTrue(is_nyse_holiday(date(2026, 11, 26)))
        sess_thx_reg = market_session(thx_dt, include_extended=False)
        self.assertFalse(sess_thx_reg["open"])
        sess_thx_ext = market_session(thx_dt, include_extended=True)
        self.assertTrue(sess_thx_ext["open"])
        self.assertEqual(sess_thx_ext["market_hours"], "all_day_hours")

        mock_dt_thx = MagicMock(wraps=datetime)
        mock_dt_thx.now.return_value = thx_dt
        with patch.object(options_live_runner, "datetime", mock_dt_thx):
            self.assertFalse(options_live_runner.is_regular_market_hours())

        # Friday, Nov 27, 2026 (Black Friday) & Thursday, Dec 24, 2026 (Christmas Eve): 13:00 ET early close
        self.assertEqual(get_nyse_early_close_time(date(2026, 11, 27)).hour, 13)
        self.assertEqual(get_nyse_early_close_time(date(2026, 12, 24)).hour, 13)

        bf_open = datetime(2026, 11, 27, 12, 15, tzinfo=NY_TZ)
        bf_after_early_close = datetime(2026, 11, 27, 13, 15, tzinfo=NY_TZ)

        for disable_xcals in (False, True):
            ctx = (
                patch.dict("sys.modules", {"exchange_calendars": None})
                if disable_xcals
                else patch.dict("sys.modules", {})
            )
            with ctx:
                s_open = market_session(bf_open, include_extended=True)
                self.assertTrue(s_open["open"])
                self.assertFalse(s_open["is_extended"])
                self.assertEqual(s_open["market_hours"], "regular_hours")
                self.assertTrue(s_open["is_early_close"])

                s_post = market_session(bf_after_early_close, include_extended=True)
                self.assertTrue(s_post["open"])
                self.assertTrue(s_post["is_extended"])
                self.assertEqual(s_post["market_hours"], "extended_hours")
                self.assertTrue(s_post["is_early_close"])

                s_reg_only = market_session(bf_after_early_close, include_extended=False)
                self.assertFalse(s_reg_only["open"])

        mock_dt_bf_open = MagicMock(wraps=datetime)
        mock_dt_bf_open.now.return_value = bf_open
        with patch.object(options_live_runner, "datetime", mock_dt_bf_open):
            self.assertTrue(options_live_runner.is_regular_market_hours())

        mock_dt_bf_closed = MagicMock(wraps=datetime)
        mock_dt_bf_closed.now.return_value = bf_after_early_close
        with patch.object(options_live_runner, "datetime", mock_dt_bf_closed):
            self.assertFalse(options_live_runner.is_regular_market_hours())

        # Accounting risk_marks treats 13:30 ET on Black Friday as off-hours (filters transient +5% stub-quote peak inflation)
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            risk_marks(ctrl.ledger, ctrl.config, 3600.0, "2026-11-27T16:00:00+00:00", 0.0)
            # 18:30 UTC == 13:30 EST (post-early-close off-hours): single +5.0% stub-quote jump does not inflate peak
            m_post = risk_marks(ctrl.ledger, ctrl.config, 3780.0, "2026-11-27T18:30:00+00:00", 0.0)
            self.assertAlmostEqual(m_post["peak"], 3600.0, places=2)
            self.assertEqual(m_post["spike_confirmations"], 1)

    def test_reconcile_atomic_ordering_and_fill_boundary_consistency_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            now_utc = datetime.now(timezone.utc)
            fresh_ts = (now_utc - timedelta(seconds=2)).isoformat()
            call_order = []
            portfolio_reads = [0]

            def fake_broker_call(tool, args=None):
                call_order.append(tool)
                if tool == "get_accounts":
                    return {
                        "accounts": [
                            {
                                "account_number": "YOUR_RH_ACCOUNT_ID",
                                "account_type": "limited_margin",
                                "option_level": "option_level_2",
                                "crypto_buying_power": "0",
                                "agentic_allowed": True,
                            }
                        ]
                    }
                if tool == "get_equity_orders":
                    return {
                        "orders": [
                            {
                                "id": "ord-fresh-buy",
                                "symbol": "AAPL",
                                "side": "buy",
                                "state": "filled",
                                "quantity": "1",
                                "cumulative_quantity": "1",
                                "average_price": "200.00",
                                "price": "200.00",
                                "last_transaction_at": fresh_ts,
                                "updated_at": fresh_ts,
                            }
                        ]
                    }
                if tool == "get_option_orders":
                    return {"orders": []}
                if tool == "get_option_positions":
                    return {"positions": []}
                if tool == "get_crypto_positions":
                    return {"results": []}
                if tool == "get_equity_quotes":
                    syms = (args or {}).get("symbols") or []
                    return {
                        "results": [
                            {
                                "quote": {
                                    "symbol": s,
                                    "state": "active",
                                    "has_traded": True,
                                    "bid_price": "199.95",
                                    "ask_price": "200.05",
                                    "last_trade_price": "200.00",
                                    "venue_bid_time": fresh_ts,
                                    "venue_ask_time": fresh_ts,
                                    "updated_at": fresh_ts,
                                }
                            }
                            for s in syms
                        ]
                    }
                if tool == "get_equity_positions":
                    return {
                        "positions": [
                            {
                                "symbol": "AAPL",
                                "quantity": "1",
                                "average_buy_price": "200.00",
                                "shares_available_for_sells": "1",
                                "shares_available_for_exercise": "1",
                            }
                        ]
                    }
                if tool == "get_portfolio":
                    portfolio_reads[0] += 1
                    # First read simulates 1-poll broker lag where cash has not yet debited ($1000 instead of $800);
                    # atomic re-read triggered by 2s fill-boundary guard returns synchronized $800 cash + $200 equity = $1000 total.
                    if portfolio_reads[0] == 1:
                        return {
                            "total_value": "1000.00",
                            "equity_value": "0.00",
                            "buying_power": {"buying_power": "1000.00", "unsettled_funds": "0.00"},
                            "cash": "1000.00",
                        }
                    return {
                        "total_value": "1000.00",
                        "equity_value": "200.00",
                        "buying_power": {"buying_power": "800.00", "unsettled_funds": "0.00"},
                        "cash": "800.00",
                    }
                if tool == "get_realized_pnl":
                    return {"summary": {"realized_pnl": "0.00"}}
                return {"results": []}

            ctrl.broker.call = MagicMock(side_effect=fake_broker_call)
            ctrl.reconcile_legacy_records = MagicMock()
            snap = ctrl.reconcile()

            # Universe quotes were pre-fetched BEFORE the atomic get_equity_positions + get_portfolio read
            first_quotes_idx = call_order.index("get_equity_quotes")
            first_pos_idx = call_order.index("get_equity_positions")
            first_port_idx = call_order.index("get_portfolio")
            self.assertLess(first_quotes_idx, first_pos_idx)
            self.assertLess(first_quotes_idx, first_port_idx)
            # Recent fill (<20s) triggered atomic re-read and prevented $1,200 double-count spike
            self.assertGreaterEqual(portfolio_reads[0], 2)
            self.assertAlmostEqual(snap["equity"], 1000.0, places=1)

    def test_opening_auction_stabilization_and_regular_spread_ceiling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            now_obs = "2026-11-11T14:31:30+00:00"  # 09:31:30 EST (1.5 mins after 09:30 open)
            open_ts = "2026-11-11T14:30:00+00:00"
            real_now = datetime.now(timezone.utc).isoformat()

            ctrl.ledger.set(
                "momentum_features",
                {
                    "AAPL": {"features": [0.035, 0.08, 0.025], "observed_at": real_now},
                },
            )
            account = {
                "observed_at": real_now,
                "complete": True,
                "exposure_complete": True,
                "equity": 3600.0,
                "buying_power": 2200.0,
                "cash": 2200.0,
                "unsettled_funds": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {},
                "option_positions": {},
                "orders": [],
                "planned_risk": 0.0,
                "theme_exposure": {},
                "option_exposure": {},
                "options_maximum_loss": 0.0,
                "quotes": {
                    "AAPL": {
                        "symbol": "AAPL",
                        "bid": 200.00,
                        "ask": 200.04,
                        "last_trade_price": 200.02,
                        "observed_at": real_now,
                        "received_at": real_now,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
            }
            ctrl.broker.call = MagicMock(
                side_effect=lambda tool, args=None: (
                    {"order_checks": {}}
                    if tool.startswith("review_")
                    else {"order": {"id": "ord-1", "state": "submitted"}}
                )
            )

            # 1) At 09:31:30 ET without catalyst (cat_score = 0.0), entry is suppressed by auction gate
            ctrl.catalyst_score = MagicMock(return_value=(0.0, []))
            with patch(
                "trading_control.service.market_session",
                return_value={
                    "open": True,
                    "session": "2026-11-11",
                    "open_time": open_ts,
                    "observed_at": now_obs,
                    "is_extended": False,
                    "market_hours": "regular_hours",
                },
            ):
                props_blocked = ctrl.screen_entries(account)
                self.assertEqual(props_blocked, [])

            # 2) At 11:00 ET (post-auction), a wide 70 bps spread ($200.00 / $201.40) is blocked by spread-to-stop ceiling
            wide_acct = dict(account)
            wide_acct["quotes"] = {
                "AAPL": {
                    **account["quotes"]["AAPL"],
                    "bid": 200.00,
                    "ask": 201.40,
                }
            }
            with patch(
                "trading_control.service.market_session",
                return_value={
                    "open": True,
                    "session": "2026-11-11",
                    "open_time": open_ts,
                    "observed_at": "2026-11-11T16:00:00+00:00",
                    "is_extended": False,
                    "market_hours": "regular_hours",
                },
            ):
                props_wide = ctrl.screen_entries(wide_acct)
                self.assertEqual(props_wide, [])

    def test_adaptive_midpoint_plus_pricing_ttl_reaper_and_stepup_retry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            real_now = datetime.now(timezone.utc).isoformat()
            ctrl.ledger.set(
                "momentum_features",
                {"AAPL": {"features": [0.04, 0.09, 0.022], "observed_at": real_now}},
            )
            ctrl.catalyst_score = MagicMock(return_value=(0.0, []))

            placed_payloads = []

            def fake_call(tool, args=None):
                if tool == "get_equity_quotes":
                    return {
                        "results": [
                            {
                                "quote": {
                                    "symbol": "AAPL",
                                    "bid_price": "20.00",
                                    "ask_price": "20.08",
                                    "last_trade_price": "20.04",
                                    "updated_at": real_now,
                                    "venue_bid_time": real_now,
                                    "venue_ask_time": real_now,
                                    "state": "active",
                                    "has_traded": True,
                                }
                            }
                        ]
                    }
                if tool.startswith("review_"):
                    return {"order_checks": {}}
                if tool == "place_equity_order":
                    placed_payloads.append(dict(args))
                    return {"order": {"id": f"eq-ord-{len(placed_payloads)}", "state": "submitted"}}
                if tool == "cancel_equity_order":
                    return {"id": (args or {}).get("order_id", "eq-ord-1"), "state": "cancelled"}
                return {"results": []}

            ctrl.broker.call = MagicMock(side_effect=fake_call)
            account = {
                "observed_at": real_now,
                "complete": True,
                "exposure_complete": True,
                "equity": 3600.0,
                "buying_power": 2200.0,
                "cash": 2200.0,
                "unsettled_funds": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {},
                "option_positions": {},
                "orders": [],
                "planned_risk": 0.0,
                "theme_exposure": {},
                "option_exposure": {},
                "options_maximum_loss": 0.0,
                "quotes": {
                    # Spread = $0.08 (40 bps on $20.04 mid): mid + 0.25 * spread = $20.06 (< $20.08 ask)
                    "AAPL": {
                        "symbol": "AAPL",
                        "bid": 20.00,
                        "ask": 20.08,
                        "last_trade_price": 20.04,
                        "observed_at": real_now,
                        "received_at": real_now,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
            }

            session_after_open = {
                "open": True,
                "session": "2026-11-11",
                "open_time": "2026-11-11T14:30:00+00:00",
                "observed_at": "2026-11-11T16:00:00+00:00",
                "is_extended": False,
                "market_hours": "regular_hours",
            }

            with patch("trading_control.service.market_session", return_value=session_after_open):
                props1 = ctrl.screen_entries(account)
                self.assertEqual(len(props1), 1)
                self.assertEqual(placed_payloads[0]["limit_price"], "20.06")
                first_ref = placed_payloads[0]["ref_id"]

                # Simulate unfilled order sitting open for 220s (> 180s TTL)
                stale_created = (datetime.now(timezone.utc) - timedelta(seconds=220)).isoformat()
                account_with_stale = {
                    **account,
                    "orders": [
                        {
                            "id": "eq-ord-1",
                            "ref_id": first_ref,
                            "symbol": "AAPL",
                            "side": "buy",
                            "state": "submitted",
                            "quantity": "10",
                            "cumulative_quantity": "0",
                            "created_at": stale_created,
                        }
                    ],
                }
                cancelled = ctrl.cancel_stale_entry_orders(account_with_stale)
                self.assertEqual(len(cancelled), 1)
                self.assertEqual(cancelled[0]["order_id"], "eq-ord-1")
                self.assertEqual(ctrl.ledger.intent(first_ref)["state"], "cancelled")
                self.assertEqual(ctrl.ledger.pending(), [])

                # Next screen_entries pass steps up once (:stepup1) to full ask $20.08
                props2 = ctrl.screen_entries(account)
                self.assertEqual(len(props2), 1)
                self.assertEqual(placed_payloads[1]["limit_price"], "20.08")
                self.assertNotEqual(placed_payloads[1]["ref_id"], first_ref)

                # A third pass in the same session does NOT re-submit
                props3 = ctrl.screen_entries(account)
                self.assertEqual(props3, [])

    def test_covariance_cluster_cap_and_online_brier_calibration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            real_now = datetime.now(timezone.utc).isoformat()

            # 1) Empirical-Bayes Beta(4,4) Brier calibration from rolling round-trip outcomes
            mem_db = Path(tmpdir) / "database" / "trading_memory.db"
            con = sqlite3.connect(mem_db)
            con.execute(
                "CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, "
                "price REAL, status TEXT, realized_pnl REAL)"
            )
            for i in range(24):
                pnl = 18.0 if i < 20 else -9.0  # 20 wins / 24 round-trips -> rolling_wr = 24/32 = 0.75
                con.execute(
                    "INSERT INTO trades VALUES (?, 'NVDA', 'sell', 1.0, 120.0, 'filled', ?)",
                    (f"rt-{i}", pnl),
                )
            con.commit()
            con.close()

            _, _, prior_hi = ctrl._load_qtpo_and_prior_outcomes()
            self.assertGreater(prior_hi.get("__global_brier_shift__", 0.0), 0.0)
            p_base = ctrl.compute_bayesian_kelly_posterior("AAPL", 0.55, [0.02, 0.04, 0.02], prior_edge={})
            p_cal = ctrl.compute_bayesian_kelly_posterior("AAPL", 0.55, [0.02, 0.04, 0.02], prior_edge=prior_hi)
            self.assertGreater(p_cal, p_base)

            # 2) Realized Covariance Tail-Correlation Cluster Cap (rho = 0.85 >= 0.70 across unclassified symbols)
            ctrl.ledger.set(
                "quant_research",
                {
                    "simulations": [],
                    "portfolio": {
                        "symbols": ["SYM_A", "SYM_B"],
                        "estimated_correlation": [
                            [1.0, 0.85],
                            [0.85, 1.0],
                        ],
                    },
                },
            )
            ctrl.config["symbols"].append("SYM_B")
            ctrl.ledger.set(
                "momentum_features",
                {"SYM_B": {"features": [0.045, 0.10, 0.022], "observed_at": real_now}},
            )
            ctrl.catalyst_score = MagicMock(return_value=(0.85, []))
            ctrl.broker.call = MagicMock(
                side_effect=lambda tool, args=None: (
                    {"order_checks": {}}
                    if tool.startswith("review_")
                    else {"order": {"id": "ord-c", "state": "submitted"}}
                )
            )

            # SYM_A already consumes $1,350 of a $3,600 portfolio (37.5%).
            # 38% correlated-cluster ceiling leaves only $18.00 room (< $140 min notional) -> blocks SYM_B!
            acct_clustered = {
                "observed_at": real_now,
                "complete": True,
                "exposure_complete": True,
                "equity": 3600.0,
                "buying_power": 1500.0,
                "cash": 1500.0,
                "unsettled_funds": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {
                    "SYM_A": {
                        "quantity": 27.0,
                        "average_cost": 50.0,
                        "last_trade_price": 50.0,
                        "market_value": 1350.0,
                        "sellable": 27.0,
                    }
                },
                "option_positions": {},
                "orders": [],
                "planned_risk": 30.0,
                "theme_exposure": {"unclassified": 1350.0},
                "option_exposure": {},
                "options_maximum_loss": 0.0,
                "quotes": {
                    "SYM_B": {
                        "symbol": "SYM_B",
                        "bid": 25.00,
                        "ask": 25.02,
                        "last_trade_price": 25.01,
                        "observed_at": real_now,
                        "received_at": real_now,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
            }
            session_midday = {
                "open": True,
                "session": "2026-11-11",
                "open_time": "2026-11-11T14:30:00+00:00",
                "observed_at": "2026-11-11T16:30:00+00:00",
                "is_extended": False,
                "market_hours": "regular_hours",
            }
            with patch("trading_control.service.market_session", return_value=session_midday):
                props_blocked = ctrl.screen_entries(acct_clustered)
                self.assertEqual(props_blocked, [])


if __name__ == "__main__":
    unittest.main()
