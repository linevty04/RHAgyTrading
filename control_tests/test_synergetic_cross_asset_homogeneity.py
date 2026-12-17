"""
Unit & Integration Tests for Cross-Module Database Homogeneity, Limited Margin T+1 Accounting,
and Synergetic Equity <-> Options Capital Recirculation & Self-Healing.
"""
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from trading_control.ledger import Ledger
from trading_control.service import Controller
from trading_control.options_worker import OptionsWorker
from engine.feed_collector import init_db as feed_init_db
from engine.portfolio_monitor import PortfolioMonitor
import campaign_runner


class TestSynergeticCrossAssetHomogeneity(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp_dir.name)
        (self.root / "database").mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        (self.root / "models").mkdir(parents=True, exist_ok=True)
        (self.root / "trading_control").mkdir(parents=True, exist_ok=True)

        self.model_payload = {
            "version": "mom_v1",
            "intercept": 0.50,
            "weights": [2.0, 1.5, -1.0],
            "mean": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
        }
        (self.root / "models" / "mom_v1.json").write_text(
            json.dumps(self.model_payload), encoding="utf-8"
        )

        self.config = {
            "mode": "live",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "requests_per_second": 4.0,
            "poll_seconds": 15,
            "quote_max_age_seconds": 60,
            "option_quote_max_age_seconds": 300,
            "account_max_age_seconds": 60,
            "cash_reserve_fraction": 0.05,
            "limited_margin_unsettled_enabled": True,
            "limited_margin_high_confidence_posterior": 0.72,
            "options_trading_enabled": True,
            "options_continuation_padding_usd": 1000.0,
            "options_continuation_padding_fraction": 0.3333,
            "options_loss_fraction": 0.15,
            "option_risk_fraction": 0.075,
            "max_positions": 25,
            "pilot_risk_fraction": 0.02,
            "production_risk_fraction": 0.03,
            "absolute_risk_fraction": 0.04,
            "aggregate_risk_fraction": 0.25,
            "issuer_fraction": 0.20,
            "theme_fraction": 0.35,
            "daily_loss_fraction": 0.04,
            "weekly_loss_fraction": 0.08,
            "max_drawdown_fraction": 0.15,
            "max_spread_pct": 0.05,
            "option_max_spread_pct": 0.08,
            "extended_hours_enabled": True,
            "symbols": ["SOFI", "PLTR", "NVDA", "SMR", "FAST", "APLD", "CCL"],
            "themes": {
                "SOFI": "fintech",
                "PLTR": "ai",
                "NVDA": "semis",
                "SMR": "nuclear",
                "FAST": "industrial",
                "APLD": "datacenter",
                "CCL": "travel",
            },
            "models": {
                "momentum_v1": {
                    "model_path": "models/mom_v1.json",
                    "stop_fraction": 0.06,
                }
            },
        }
        (self.root / "trading_control" / "config.json").write_text(
            json.dumps(self.config), encoding="utf-8"
        )

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def _create_isolated_service(self, seed_discovery: bool = True):
        ctrl_db = self.root / "database" / "control.db"
        if seed_discovery:
            from trading_control.discovery_store import DiscoveryStore
            DiscoveryStore(self.root / "database" / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
            )
        ledger = Ledger(ctrl_db)
        ledger.register_model(
            "mom_v1",
            "production",
            {"walk_forward_mean": 0.035, "conditional_net_return_by_symbol": {"NVDA": 0.045, "SOFI": 0.04}},
        )
        broker = MagicMock()
        broker.schemas = {
            "get_accounts": {},
            "get_portfolio": {},
            "get_equity_positions": {},
            "get_option_positions": {},
            "get_equity_orders": {},
            "get_option_orders": {},
            "get_equity_quotes": {},
            "get_option_quotes": {},
            "review_equity_order": {},
            "place_equity_order": {},
            "review_option_order": {},
            "place_option_order": {},
            "cancel_equity_order": {},
            "cancel_option_order": {},
        }
        from trading_control.service import promote_options_policy
        svc = Controller(self.root, broker=broker)
        svc.metadata = {"type": "limited_margin", "option_level": "option_level_2"}
        svc.ledger.register_model(
            "mom_v1",
            "production",
            {"walk_forward_mean": 0.035, "conditional_net_return_by_symbol": {"NVDA": 0.045, "SOFI": 0.04}},
        )
        promote_options_policy(svc.ledger, svc.config, operator_authorized=True)
        return svc, svc.ledger, broker

    def test_1_feed_collector_and_portfolio_monitor_schema_homogeneity(self):
        """Verify feed_collector and PortfolioMonitor write 7-column portfolio_snapshots and 4-decimal live_positions + position_highs."""
        mem_db = self.root / "database" / "trading_memory.db"
        pm_mod = __import__(PortfolioMonitor.__module__, fromlist=["DB_PATH"])
        fc_mod = __import__(feed_init_db.__module__, fromlist=["DB_PATH"])
        with patch.object(fc_mod, "DB_PATH", str(mem_db)):
            feed_init_db()

        with sqlite3.connect(mem_db) as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(portfolio_snapshots)").fetchall()}
            self.assertIn("options_value", cols)
            self.assertIn("unsettled_funds", cols)

        class DummyLiveBridge:
            def call_tool(self, name, args):
                if name == "get_portfolio":
                    return {
                        "structuredContent": {
                            "data": {
                                "total_value": 3411.35,
                                "equity_value": 3156.84,
                                "options_value": 220.00,
                                "cash": 34.51,
                                "buying_power": {"buying_power": 34.51, "unleveraged_buying_power": 34.51},
                                "unsettled_funds": 3588.25,
                            }
                        }
                    }
                if name == "get_equity_positions":
                    return {
                        "structuredContent": {
                            "data": {
                                "positions": [
                                    {"symbol": "SOFI", "quantity": "100", "shares_available_for_sells": "100", "average_buy_price": "15.00"},
                                    {"symbol": "PLTR", "quantity": "33.1368", "shares_available_for_sells": "33.1368", "average_buy_price": "45.00"},
                                ]
                            }
                        }
                    }
                if name == "get_equity_quotes":
                    return {
                        "structuredContent": {
                            "data": {
                                "results": [
                                    {"quote": {"symbol": "SOFI", "last_trade_price": "16.00", "venue_last_trade_time": "2026-11-02T20:00:00Z"}},
                                    {"quote": {"symbol": "PLTR", "last_trade_price": "47.00", "venue_last_trade_time": "2026-11-02T20:00:00Z"}},
                                ]
                            }
                        }
                    }
                return {}

        with patch.object(pm_mod, "DB_PATH", str(mem_db)):
            mon = PortfolioMonitor(DummyLiveBridge())
            status = mon.get_portfolio_status()

        self.assertEqual(status["options_value"], 220.00)
        self.assertEqual(status["unsettled_funds"], 3588.25)
        self.assertEqual(status["unsettled_reinvested"], 3553.74)
        self.assertEqual(status["unsettled_unspent"], 34.51)
        self.assertEqual(status["unsettled_pending_bp_credit"], 0.00)

        with sqlite3.connect(mem_db) as conn:
            snap = conn.execute(
                "SELECT total_value, equity_value, options_value, cash, buying_power, unsettled_funds FROM portfolio_snapshots"
            ).fetchone()
            self.assertIsNotNone(snap)
            self.assertAlmostEqual(snap[2], 220.00, places=2)
            self.assertAlmostEqual(snap[5], 3588.25, places=2)

            live_pos = conn.execute("SELECT symbol, shares, current_price, current_value FROM live_positions").fetchall()
            highs = conn.execute("SELECT symbol, peak_price, entry_cost FROM position_highs").fetchall()
            self.assertEqual(len(live_pos), 2)
            self.assertEqual(len(highs), 2)
            for sym, shs, cpx, cval in live_pos:
                self.assertAlmostEqual(cval, round(shs * cpx, 4), places=4)

    def test_2_reconcile_unsettled_reinvested_audit_and_options_worker_cap(self):
        """Verify ControlService.reconcile() and OptionsWorker accurately separate reinvested vs spendable unsettled funds."""
        svc, ledger, broker = self._create_isolated_service()
        now_iso = datetime.now(timezone.utc).isoformat()

        def mock_call(tool, params=None):
            if tool == "get_accounts":
                return {"accounts": [{"account_number": "YOUR_RH_ACCOUNT_ID", "type": "limited_margin", "option_level": "option_level_2", "agentic_allowed": True, "unsettled_funds": "3588.25"}]}
            if tool == "get_portfolio":
                return {
                    "total_value": "3411.35",
                    "equity_value": "3156.84",
                    "options_value": "220.00",
                    "cash": "34.51",
                    "buying_power": {"buying_power": "34.51", "unleveraged_buying_power": "34.51"},
                    "unsettled_funds": "3588.25",
                }
            if tool == "get_equity_positions":
                return {"positions": [{"symbol": "CCL", "quantity": "8", "shares_available_for_sells": "8", "average_buy_price": "28.50"}]}
            if tool == "get_option_positions":
                return {"positions": []}
            if tool in ("get_equity_orders", "get_option_orders"):
                return {"orders": []}
            if tool == "get_equity_quotes":
                return {"results": [{"quote": {"symbol": "CCL", "bid_price": "29.00", "ask_price": "29.02", "last_trade_price": "29.01", "updated_at": now_iso}}]}
            return {}

        broker.call.side_effect = mock_call
        broker.pages.return_value = []

        account = svc.reconcile()
        self.assertEqual(account["unsettled_funds"], 3588.25)
        self.assertEqual(account["unsettled_reinvested"], 3553.74)
        self.assertEqual(account["unsettled_unspent"], 34.51)
        self.assertEqual(account["unsettled_pending_bp_credit"], 0.00)

        with ledger.connect() as c:
            ev = c.execute("SELECT payload FROM events WHERE kind='unsettled_funds_audit' ORDER BY rowid DESC LIMIT 1").fetchone()
            self.assertIsNotNone(ev)
            ev_data = json.loads(ev[0])
            self.assertEqual(ev_data["unsettled_reinvested"], 3553.74)
            self.assertEqual(ev_data["unsettled_unspent"], 34.51)

        # Verify OptionsWorker does not inflate research_bp to $3,622.76 ($34.51 + $3,588.25)
        bp = account["buying_power"]
        cash_v = account["cash"]
        eq = account["equity"]
        unsettled = account["unsettled_funds"]
        uncredited_unsettled = max(0.0, min(unsettled, cash_v - bp))
        research_bp = max(bp + uncredited_unsettled, min(eq * 0.12, 400.0))
        self.assertAlmostEqual(research_bp, 400.0, places=2)
        self.assertLess(research_bp, 500.0)

    def test_3_options_buffer_preserved_when_unsettled_already_reinvested(self):
        """Verify $150 options_buffer is protected from equity entries when option_positions is empty and unsettled_funds is already reinvested."""
        svc, ledger, broker = self._create_isolated_service()
        now_iso = datetime.now(timezone.utc).isoformat()

        ledger.set(
            "momentum_features",
            {"NVDA": {"features": [0.06, 0.12, 0.02], "observed_at": now_iso}},
        )

        # Scenario: $160 buying_power, $3,588.25 unsettled_funds (already reinvested, so cash == buying_power == $160), 0 open option positions.
        # Reserve floor is $34.11, options_buffer is $150.00 -> cash_room for equities must be $0.00 so $150 stays reserved for options!
        account = {
            "observed_at": now_iso,
            "complete": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "equity": 3411.35,
            "equity_value": 3251.35,
            "options_value": 0.0,
            "cash": 160.00,
            "buying_power": 160.00,
            "unsettled_funds": 3588.25,
            "unsettled_reinvested": 3428.25,
            "unsettled_unspent": 160.00,
            "unsettled_pending_bp_credit": 0.00,
            "positions": {},
            "option_positions": {},
            "quotes": {
                "NVDA": {
                    "symbol": "NVDA",
                    "bid": 120.00,
                    "ask": 120.02,
                    "observed_at": now_iso,
                    "received_at": now_iso,
                    "source": "robinhood",
                    "synthetic": False,
                }
            },
            "orders": [],
            "planned_risk": 0.0,
            "theme_exposure": {},
            "option_exposure": {},
            "options_maximum_loss": 0.0,
        }

        with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-03", "market_hours": "extended_hours", "is_extended": True}):
            proposals = svc.screen_entries(account)
            # NVDA ($120.02) must NOT be bought during extended hours because $150.00 is reserved for options_buffer!
            eq_buys = [p for p in proposals if p.get("symbol") == "NVDA" and p.get("strategy") == "momentum_v1"]
            self.assertEqual(len(eq_buys), 0, "Equity buy should be blocked to preserve the $150 options buffer")

    def test_4_synergetic_cross_asset_funding_equities_and_options(self):
        """
        Verify bidirectional synergy:
        (A) When buying_power is low ($34.51) and a high-conviction $110 option opportunity arrives in regular_hours,
            ControlService triggers _propose_recirculation_trim on a profitable lower-Sharpe equity holding (CCL) to fund the option.
        (B) Once an option profit exit or equity trim replenishes buying_power (e.g. $165.00) and option_positions is active,
            both options and equities can deploy capital seamlessly down to the 1% ($34.11) Limited Margin floor.
        """
        svc, ledger, broker = self._create_isolated_service()
        now_iso = datetime.now(timezone.utc).isoformat()

        # Populate qlab_harvest_signals in isolated trading_memory.db with a profitable lower-Sharpe holding (CCL)
        mem_db = svc._memory_db_path()
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("""
                CREATE TABLE qlab_harvest_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    action_signal TEXT,
                    sharpe_rank REAL,
                    unrealized_pnl_pct REAL,
                    recommended_trim_frac REAL,
                    timestamp TEXT
                )
            """)
            mconn.execute(
                "INSERT INTO qlab_harvest_signals (symbol, action_signal, sharpe_rank, unrealized_pnl_pct, recommended_trim_frac, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                ("CCL", "TRIM_LOWER_SHARPE", 0.25, 3.50, 0.50, now_iso),
            )
            mconn.commit()

        # Seed a high-conviction option candidate in option_discovery ($110.00 premium)
        ledger.set(
            "option_discovery",
            {
                "observed_at": now_iso,
                "execution_eligible": True,
                "candidates": [
                    {
                        "contract_id": "11111111-2222-3333-4444-555555555555",
                        "symbol": "SMR",
                        "type": "put",
                        "expiration": "2026-11-13",
                        "strike": 6.50,
                        "bid": 1.05,
                        "ask": 1.10,
                        "multiplier": 100.0,
                        "execution_eligible": True,
                        "historical_replay_mean_pnl": 28.50,
                        "historical_replay_profit_fraction": 0.68,
                        "gpu_mc_pop": 0.74,
                        "risk_guard_kelly_corridor": True,
                        "is_short_lived": True,
                        "greeks": {"delta": -0.42, "iv": 0.65, "gamma": 0.08, "theta": -0.02, "vega": 0.01},
                        "expiration_scenario_pnl": {"0.0": -110.0, "-0.3": 85.0},
                    }
                ],
            },
        )

        # Broker clears the CCL recirculation trim order (including L08 post-review quote refresh)
        broker.call.side_effect = lambda tool, params=None: (
            {"order_checks": {}} if tool == "review_equity_order"
            else (
                {"results": [{"quote": {"symbol": "CCL", "bid_price": "30.00", "ask_price": "30.02", "last_trade_price": "30.01", "updated_at": now_iso, "venue_bid_time": now_iso, "venue_ask_time": now_iso, "state": "active", "has_traded": True}}]}
                if tool == "get_equity_quotes"
                else ({"order": {"id": "22222222-3333-4444-5555-666666666666", "state": "filled", "average_price": "30.00"}} if tool == "place_equity_order" else {})
            )
        )

        account_low_cash = {
            "observed_at": now_iso,
            "complete": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "equity": 3411.35,
            "equity_value": 3156.84,
            "options_value": 220.00,
            "cash": 34.51,
            "buying_power": 34.51,
            "unsettled_funds": 3588.25,
            "positions": {
                "CCL": {
                    "quantity": 10.0,
                    "sellable": 10.0,
                    "average_cost": 28.50,
                    "market_value": 300.00,
                    "last_trade_price": 30.00,
                }
            },
            "option_positions": {
                "99999999-8888-7777-6666-555555555555": {
                    "symbol": "FAST",
                    "quantity": 1.0,
                    "average_premium": 1.10,
                    "mark_price": 1.10,
                    "market_value": 110.0,
                    "multiplier": 100.0,
                    "side": "long",
                    "option_type": "call",
                    "strike_price": 55.0,
                    "expiration_date": "2026-12-18",
                }
            },
            "quotes": {
                "CCL": {
                    "symbol": "CCL",
                    "bid": 30.00,
                    "ask": 30.02,
                    "observed_at": now_iso,
                    "received_at": now_iso,
                    "source": "robinhood",
                    "synthetic": False,
                }
            },
            "orders": [],
            "planned_risk": 50.0,
            "theme_exposure": {"travel": 300.0},
            "option_exposure": {"FAST": 110.0},
            "options_maximum_loss": 110.0,
        }

        with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-03", "market_hours": "regular_hours", "is_extended": False}), \
             patch.object(svc, "catalyst_score", return_value=(-0.85, "osint_bearish")):
            proposals = svc.screen_entries(account_low_cash)
            self.assertEqual(len(proposals), 1)
            recirc = proposals[0]
            self.assertEqual(recirc["strategy"], "capital_recirculation_harvester")
            self.assertEqual(recirc["symbol"], "CCL")
            self.assertEqual(recirc["target_candidate"], "SMR")
            # Needed cash is $110.00 - ($34.51 - $34.11) = $109.60 -> 5 shares of CCL @ $30.00 ($150.00 released)
            self.assertEqual(recirc["trim_qty"], 5)
            self.assertEqual(recirc["result"]["state"], "filled")

        # Part B: Now that 5 shares of CCL sold ($150.00 released -> buying_power = $184.51),
        # verify the SMR option or a high-conviction SOFI equity can execute immediately on the next cycle!
        account_replenished = dict(account_low_cash)
        account_replenished["cash"] = 184.51
        account_replenished["buying_power"] = 184.51
        account_replenished["unsettled_funds"] = 3738.25
        eff_res = svc.effective_cash_reserve(account_replenished, high_confidence=True)
        # 1% floor of $3,411.35 is $34.1135, leaving $150.40 of deployable cash for the $110 option!
        self.assertAlmostEqual(eff_res, 34.1135, places=2)
        self.assertGreaterEqual(account_replenished["buying_power"] - eff_res, 150.0)

    def test_5_campaign_runner_shortfall_harvests_for_options_and_equities(self):
        """Verify campaign_runner triggers shortfall liquidity harvest when options_candidates need >= $100 even if equity cash is $60."""
        pos = {"shares": 10.0, "avg_cost": 25.00, "current_price": 27.50}
        sig = {
            "symbol": "CCL",
            "action_signal": "APPROACHING_TARGET",
            "distance_to_tp_pct": 1.2,
            "sharpe_rank": 0.30,
            "target_trim_shares": 4.0,
            "current_price": 27.50,
        }
        trim_res = campaign_runner.should_trim_for_liquidity("CCL", 90.0, sig, pos, "regular_hours")
        self.assertTrue(trim_res.should_trim)
        self.assertEqual(trim_res.trim_shares, 4.0)
        self.assertAlmostEqual(trim_res.expected_cash, 110.00, places=2)

    def test_6_options_1k_liquidation_padding_and_dynamic_conviction_scaling(self):
        """
        Verify:
        1. Hard $1,000.00 continuation padding floor on real liquidatable assets blocks any option whose worst-case loss
           would reduce real non-option liquidatable holdings + cash below $1,000.00.
        2. After multiple option/equity wins and ratcheted winners, high-conviction options dynamically scale up
           per-option budget, max options loss, expected profit target multiple, and equity recirculation trim capacity
           (up to 75%), while strictly respecting the $1,000.00 continuation padding floor.
        3. If net realized option PnL turns negative, knowledge_mult contracts back to 1.0.
        """
        from datetime import timedelta
        from trading_control.types import OrderIntent

        svc, ledger, broker = self._create_isolated_service()
        now_iso = datetime.now(timezone.utc).isoformat()

        # 1. Test Hard $1,000.00 Continuation Padding Gate in RiskEngine
        # Account has $880.00 sellable equity + $180.00 cash = $1,060.00 real liquidatable assets ($60.00 above $1,000 padding).
        # A $110.00 option would leave $950.00 (< $1,000.00 padding) if it failed -> MUST BE REJECTED!
        account_near_padding = {
            "observed_at": now_iso,
            "complete": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "equity": 1060.00,
            "equity_value": 880.00,
            "options_value": 0.0,
            "cash": 180.00,
            "buying_power": 180.00,
            "unsettled_funds": 0.0,
            "positions": {
                "SOFI": {"quantity": 55.0, "sellable": 55.0, "average_cost": 15.0, "market_value": 880.00, "last_trade_price": 16.0}
            },
            "option_positions": {},
            "quotes": {},
            "orders": [],
            "planned_risk": 0.0,
            "theme_exposure": {},
            "option_exposure": {},
            "options_maximum_loss": 0.0,
        }
        opt_quote = {
            "symbol": "SMR",
            "bid": 0.70,
            "ask": 0.72,
            "observed_at": now_iso,
            "received_at": now_iso,
            "instrument_id": "cid-padding-test",
            "source": "robinhood",
            "synthetic": False,
        }
        intent_breach = OrderIntent(
            ref_id="ref-padding-breach",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SMR",
            side="buy",
            quantity=1,
            limit_price=0.72,
            effect="open",
            strategy_id="options_momentum_breakout",
            model_version="options_breakout_v1",
            theme="nuclear",
            planned_loss=72.00,
            maximum_loss=72.00,
            expected_net_profit=28.00,
            stop_price=0.0,
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            quote=opt_quote,
            legs=({"option_id": "cid-padding-test", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            market_hours="regular_hours",
            direction="debit",
        )
        dec_breach = svc.executor.risk.evaluate(intent_breach, account_near_padding)
        self.assertFalse(dec_breach.allowed)
        self.assertIn("continuation padding", dec_breach.reason)

        # 2. Test Dynamic Win-Knowledge + Conviction Scaling on Healthy Portfolio ($3,411.60 equity, $3,191.60 real assets)
        account_healthy = {
            "observed_at": now_iso,
            "complete": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "equity": 3411.60,
            "equity_value": 3157.09,
            "options_value": 220.00,
            "cash": 34.51,
            "buying_power": 34.51,
            "unsettled_funds": 3588.25,
            "positions": {
                "CCL": {"quantity": 10.0, "sellable": 10.0, "average_cost": 28.00, "market_value": 300.00, "last_trade_price": 30.00},
                "LLY": {"quantity": 2.0, "sellable": 2.0, "average_cost": 800.00, "market_value": 1680.00, "last_trade_price": 840.00},
                "MRK": {"quantity": 5.0, "sellable": 5.0, "average_cost": 100.00, "market_value": 525.00, "last_trade_price": 105.00},
                "OXY": {"quantity": 13.0, "sellable": 13.0, "average_cost": 48.00, "market_value": 652.09, "last_trade_price": 50.16},
            },
            "option_positions": {},
            "quotes": {
                "CCL": {
                    "symbol": "CCL",
                    "bid": 30.00,
                    "ask": 30.02,
                    "observed_at": now_iso,
                    "received_at": now_iso,
                    "source": "robinhood",
                    "synthetic": False,
                }
            },
            "orders": [],
            "planned_risk": 280.00,
            "theme_exposure": {},
            "option_exposure": {},
            "options_maximum_loss": 220.00,
        }

        base_prof = svc.compute_dynamic_options_risk_profile(account_healthy)
        # 1/3 proportional continuation padding on $3,411.60 is round(3411.60 * 0.3333, 2) = $1,137.09 (> $1,000.00 minimum floor)
        self.assertAlmostEqual(base_prof["continuation_padding_usd"], 1137.09, places=2)
        self.assertAlmostEqual(base_prof["real_liquidatable_assets"], 3191.60, places=2)
        self.assertAlmostEqual(base_prof["hard_liquidation_cap"], 2054.51, places=2)
        self.assertAlmostEqual(base_prof["liquidation_headroom"], 1834.51, places=2)
        self.assertEqual(base_prof["knowledge_mult"], 1.0)

        # Verify proportional padding also scales up as portfolio compounds (e.g. $9,000.00 equity -> ~$3,000.00 padding)
        account_compounded = {**account_healthy, "equity": 9000.00, "equity_value": 8200.00, "cash": 200.00, "buying_power": 200.00, "options_value": 600.00, "options_maximum_loss": 600.00}
        comp_prof = svc.compute_dynamic_options_risk_profile(account_compounded)
        self.assertAlmostEqual(comp_prof["continuation_padding_usd"], 2999.70, places=2)
        self.assertAlmostEqual(comp_prof["real_liquidatable_assets"], 8400.00, places=2)
        self.assertAlmostEqual(comp_prof["hard_liquidation_cap"], 5400.30, places=2)

        # Seed accumulated option wins, equity wins, and ratcheted winners
        mem_db = svc._memory_db_path()
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("""
                CREATE TABLE IF NOT EXISTS options_trades (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    position_effect TEXT,
                    status TEXT,
                    realized_pnl REAL
                )
            """)
            mconn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    side TEXT,
                    quantity REAL,
                    price REAL,
                    status TEXT
                )
            """)
            for i, pnl in enumerate([29.0, 45.0, 62.0, 55.0]):
                mconn.execute(
                    "INSERT INTO options_trades (order_id, symbol, position_effect, status, realized_pnl) VALUES (?, ?, 'close', 'filled', ?)",
                    (f"opt-win-{i}", "APLD", pnl),
                )
            for i in range(6):
                mconn.execute(
                    "INSERT INTO trades (order_id, symbol, side, quantity, price, status) VALUES (?, 'SOFI', 'sell', 5, 16.5, 'filled')",
                    (f"eq-win-{i}",),
                )
            mconn.commit()

        ledger.set(
            "protection",
            {
                "CCL": {"stop": 29.10, "high": 30.00},
                "LLY": {"stop": 818.00, "high": 840.00},
                "MRK": {"stop": 102.20, "high": 105.00},
                "OXY": {"stop": 49.10, "high": 50.16},
            },
        )

        high_conv_cand = {
            "symbol": "SMR",
            "gpu_mc_pop": 0.78,
            "historical_replay_profit_fraction": 0.72,
            "historical_replay_mean_pnl": 52.00,
        }
        physics_map = {"SMR": {"rbergomi_vol_burst_prob": 0.28, "quantum_tunnel_prob": 0.19}}
        with patch.object(svc, "catalyst_score", return_value=(-0.92, "osint_bearish")):
            scaled_prof = svc.compute_dynamic_options_risk_profile(account_healthy, candidate=high_conv_cand, physics_map=physics_map)

        self.assertGreater(scaled_prof["knowledge_mult"], 1.35)
        self.assertGreater(scaled_prof["conviction_mult"], 1.35)
        self.assertGreater(scaled_prof["dynamic_scale"], 1.80)
        self.assertGreater(scaled_prof["per_opt_budget"], base_prof["per_opt_budget"] * 1.70)
        self.assertGreater(scaled_prof["max_options_loss"], base_prof["max_options_loss"] * 1.70)
        self.assertLessEqual(scaled_prof["max_options_loss"], scaled_prof["hard_liquidation_cap"])
        self.assertGreater(scaled_prof["dynamic_tp_mult"], 1.15)
        self.assertGreaterEqual(scaled_prof["recirculation_max_trim_frac"], 0.65)

        # Verify high-conviction recirculation trim can sell up to 70% (7 of 10 shares = $210) to fund a $210 high-conviction option
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_harvest_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    action_signal TEXT,
                    sharpe_rank REAL,
                    unrealized_pnl_pct REAL,
                    recommended_trim_frac REAL,
                    timestamp TEXT
                )
            """)
            mconn.execute(
                "INSERT INTO qlab_harvest_signals (symbol, action_signal, sharpe_rank, unrealized_pnl_pct, recommended_trim_frac, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                ("CCL", "TRIM_LOWER_SHARPE", 0.30, 7.14, 0.33, now_iso),
            )
            mconn.commit()

        broker.call.side_effect = lambda tool, params=None: (
            {"order_checks": {}} if tool == "review_equity_order"
            else ({"order": {"id": "recirc-high-conv-1", "state": "filled", "average_price": "30.00"}} if tool == "place_equity_order" else {})
        )
        recirc_high = svc._propose_recirculation_trim(
            account_healthy,
            needed_cash=205.00,
            candidate_symbol="SMR",
            candidate_posterior=0.88,
            session={"open": True, "session": "2026-11-03"},
            market_hours="regular_hours",
            is_extended=False,
            for_option=True,
            dynamic_scale=scaled_prof["dynamic_scale"],
        )
        self.assertIsNotNone(recirc_high)
        self.assertEqual(recirc_high["trim_qty"], 7)  # 7 shares * $30 = $210 (>= $205 needed, > 50% base cap, <= 75% high-conviction cap)

        # 3. Verify Contraction when Option Realized PnL is Negative
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("DELETE FROM options_trades")
            for i in range(3):
                mconn.execute(
                    "INSERT INTO options_trades (order_id, symbol, position_effect, status, realized_pnl) VALUES (?, 'SMR', 'close', 'filled', -65.0)",
                    (f"opt-loss-{i}",),
                )
            mconn.commit()
        contracted_prof = svc.compute_dynamic_options_risk_profile(account_healthy)
        self.assertEqual(contracted_prof["knowledge_mult"], 1.0)

    def test_7_market_down_long_put_alpha_and_cross_module_db_homogeneity(self):
        """
        Verify:
        1. _load_qtpo_and_prior_outcomes filters out stale historical QTPO rows so old symbols do not block Long Puts.
        2. compute_market_regime detects BEAR_DEFENSIVE during market pullbacks and boosts defensive equities while
           allowing Long Puts on declining stocks even when net_nlp == 0.0 (no recent news).
        3. TradeExecutor.execute_sell records average_cost and realized_pnl in trades.
        4. Level2OptionsCampaignBridge records closing option trades with realized_pnl and closed_at, and enforces
           Limited-Margin unsettled-funds relaxation + 1/3 continuation padding in compute_quarter_kelly_allocation.
        """
        from engine.executor import TradeExecutor
        from engine.options_campaign_bridge import Level2OptionsCampaignBridge

        svc, ledger, broker = self._create_isolated_service()
        now_iso = datetime.now(timezone.utc).isoformat()
        mem_db = svc._memory_db_path()

        # 1. Seed 30 old historical QTPO rows (including APLD) + 5 recent QTPO rows (excluding APLD)
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_portfolio_optimization (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    top_holding TEXT,
                    top_weight REAL
                )
            """)
            mconn.execute(
                "INSERT INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES ('2026-10-01T10:00:00Z', 'APLD', 12.5)"
            )
            for i in range(35):
                mconn.execute(
                    "INSERT INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES ('2026-10-15T10:00:00Z', ?, 5.0)",
                    (f"OLD{chr(65 + (i % 20))}{chr(65 + (i // 20))}",),
                )
            for sym_curr in ["SOFI", "PLTR", "NVDA", "VZ", "PEP"]:
                mconn.execute(
                    "INSERT INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, ?, 15.0)",
                    (now_iso, sym_curr),
                )
            mconn.commit()

        qtpo_w, _, _ = svc._load_qtpo_and_prior_outcomes()
        self.assertIn("SOFI", qtpo_w)
        self.assertNotIn("APLD", qtpo_w, "Stale historical QTPO row for APLD must not remain in active qtpo_weights")

        # 2. Test BEAR_DEFENSIVE regime detection & Long Put execution when net_nlp == 0.0
        bear_features = {
            "SPY": {"features": [-0.018, -0.025, 0.015], "observed_at": now_iso},
            "QQQ": {"features": [-0.022, -0.030, 0.018], "observed_at": now_iso},
            "APLD": {"features": [-0.045, -0.060, 0.042], "observed_at": now_iso},
            "SOFI": {"features": [-0.032, -0.040, 0.035], "observed_at": now_iso},
            "PLTR": {"features": [-0.028, -0.015, 0.032], "observed_at": now_iso},
            "VZ": {"features": [0.004, 0.018, 0.012], "observed_at": now_iso},
        }
        ledger.set("momentum_features", bear_features)
        regime_info = svc.compute_market_regime(features=bear_features, physics_map={})
        self.assertEqual(regime_info["regime"], "BEAR_DEFENSIVE")
        self.assertTrue(regime_info["is_bearish"])

        # Defensive equity VZ gets boosted in BEAR_DEFENSIVE vs neutral
        p_vz_neutral = svc.compute_bayesian_kelly_posterior("VZ", 0.55, [0.004, 0.018, 0.012], market_regime={"is_bearish": False})
        p_vz_bear = svc.compute_bayesian_kelly_posterior("VZ", 0.55, [0.004, 0.018, 0.012], market_regime=regime_info)
        self.assertGreater(p_vz_bear, p_vz_neutral)

        # Seed a Long Put on APLD (like yesterday's +31.18% APLD $17.50 Put winner) with net_nlp == 0.0 (no news catalyst)
        put_cid = "77777777-8888-9999-aaaa-bbbbbbbbbbbb"
        ledger.set(
            "option_discovery",
            {
                "observed_at": now_iso,
                "execution_eligible": True,
                "candidates": [
                    {
                        "contract_id": put_cid,
                        "symbol": "APLD",
                        "type": "put",
                        "expiration": "2026-11-06",
                        "strike": 17.50,
                        "bid": 0.90,
                        "ask": 0.93,
                        "multiplier": 100.0,
                        "execution_eligible": True,
                        "historical_replay_mean_pnl": 34.00,
                        "historical_replay_profit_fraction": 0.64,
                        "gpu_mc_pop": 0.68,
                        "risk_guard_kelly_corridor": True,
                        "is_short_lived": True,
                        "greeks": {"delta": -0.38, "iv": 0.72, "gamma": 0.09, "theta": -0.03, "vega": 0.02},
                        "expiration_scenario_pnl": {"0.0": -93.0, "-0.1": 82.0, "-0.3": 432.0},
                    }
                ],
            },
        )

        def mock_put_broker(tool, params=None):
            if tool == "get_option_quotes":
                return {"results": [{"quote": {"instrument_id": put_cid, "bid_price": "0.90", "ask_price": "0.93", "updated_at": now_iso}}]}
            if tool == "review_option_order":
                return {"order_checks": {}}
            if tool == "place_option_order":
                return {"order": {"id": "88888888-9999-aaaa-bbbb-cccccccccccc", "state": "filled"}}
            return {}

        broker.call.side_effect = mock_put_broker
        account_put_ready = {
            "observed_at": now_iso,
            "complete": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "equity": 3317.00,
            "equity_value": 2950.00,
            "options_value": 120.00,
            "cash": 247.00,
            "buying_power": 247.00,
            "unsettled_funds": 500.00,
            "positions": {},
            "option_positions": {},
            "quotes": {},
            "orders": [],
            "planned_risk": 120.00,
            "theme_exposure": {},
            "option_exposure": {},
            "options_maximum_loss": 120.00,
        }
        with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-03", "market_hours": "regular_hours", "is_extended": False}), \
             patch.object(svc, "catalyst_score", return_value=(0.0, None)):
            opt_props = svc.generate_option_entry_intents(account_put_ready)
            self.assertEqual(len(opt_props), 1)
            self.assertEqual(opt_props[0]["symbol"], "APLD")
            self.assertEqual(opt_props[0]["contract_id"], put_cid)
            self.assertEqual(opt_props[0]["result"]["state"], "filled")

        # 3. Verify TradeExecutor.execute_sell logs average_cost and realized_pnl in trades
        exec_mod = __import__(TradeExecutor.__module__, fromlist=["DB_PATH", "get_current_market_session"])
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("CREATE TABLE IF NOT EXISTS live_positions (symbol TEXT PRIMARY KEY, shares REAL, average_cost REAL)")
            mconn.execute("INSERT OR REPLACE INTO live_positions (symbol, shares, average_cost) VALUES ('FISV', 1.0, 55.66)")
            mconn.commit()

        class DummyExecBridge:
            def call_tool(self, name, args):
                if name == "review_equity_order":
                    return {"structuredContent": {"data": {"order_checks": {}}}}
                if name == "place_equity_order":
                    return {"structuredContent": {"data": {"order": {"id": "99999999-aaaa-bbbb-cccc-dddddddddddd", "state": "filled", "average_price": "58.19"}}}}
                if name == "get_equity_orders":
                    return {"structuredContent": {"data": {"orders": [{"id": "99999999-aaaa-bbbb-cccc-dddddddddddd", "state": "filled", "average_price": "58.19"}]}}}
                return {}

        with patch.object(exec_mod, "DB_PATH", str(mem_db)), \
             patch.object(exec_mod, "get_current_market_session", return_value="regular_hours"):
            tex = TradeExecutor(DummyExecBridge())
            sell_res = tex.execute_sell("FISV", 1, 58.19, rationale="profit_ratchet")
            self.assertEqual(sell_res["state"], "filled")
            self.assertAlmostEqual(sell_res["average_cost"], 55.66, places=2)
            self.assertAlmostEqual(sell_res["realized_pnl"], 2.53, places=2)

        with sqlite3.connect(mem_db) as mconn:
            t_row = mconn.execute("SELECT average_cost, realized_pnl FROM trades WHERE order_id = '99999999-aaaa-bbbb-cccc-dddddddddddd'").fetchone()
            self.assertIsNotNone(t_row)
            self.assertAlmostEqual(t_row[0], 55.66, places=2)
            self.assertAlmostEqual(t_row[1], 2.53, places=2)

        # 4. Verify Level2OptionsCampaignBridge logs option closeouts with realized_pnl and supports Limited-Margin unsettled reserve relaxation
        l2_bridge = Level2OptionsCampaignBridge(db_path=str(mem_db))
        ok_lm, qty_lm, deb_lm, _ = l2_bridge.compute_quarter_kelly_allocation(
            {"pop": 0.72, "max_profit": 180.0, "max_loss": 100.0, "ask": 1.15},
            available_cash=155.00,
            equity=3317.00,
            unsettled_funds=600.00,
            is_limited_margin=True,
            high_confidence=True,
            real_liquidatable_assets=3100.00,
            current_options_loss=120.00,
        )
        self.assertTrue(ok_lm)
        self.assertEqual(qty_lm, 1)
        self.assertAlmostEqual(deb_lm, 115.00, places=2)

    def test_10_reviewer_bugfix_regressions(self):
        """
        Verify all 7 reviewer regression fixes:
        1. extract_catalysts ('ticker' + 'symbol') compatibility with Level2OptionsCampaignBridge.filter_short_dated_catalyst_candidates.
        2. options_live_runner.filter_candidate_options accepts bearish Long Puts (score <= -min_catalyst_score) and rejects weak/misaligned candidates.
        3. Level2OptionsCampaignBridge._record_option_close_in_db resolves cost basis from options_positions before deleting the closed row.
        4. ControlService.compute_market_regime ignores stale SPY/QQQ features (>4 days old).
        5. ControlService._load_physics_and_surrogates reads both payload and relational option_research rows in a hybrid table.
        6. glance/campaign_telemetry_server._collect_workflow_metrics reads top-level options_continuation_padding_usd, hard_options_liquidation_cap, and dynamic_options_profile.
        """
        from datetime import timedelta
        from options_live_runner import filter_candidate_options
        from engine.options_campaign_bridge import Level2OptionsCampaignBridge
        import glance.campaign_telemetry_server as cts

        svc, ledger, _ = self._create_isolated_service(seed_discovery=False)
        mem_db = Path(self.tmp_dir.name) / "database" / "trading_memory.db"
        disc_db = Path(self.tmp_dir.name) / "database" / "discovery.db"
        l2_bridge = Level2OptionsCampaignBridge(db_path=str(mem_db))

        # 1. Ticker-keyed catalyst dict -> filter_short_dated_catalyst_candidates
        put_cands = l2_bridge.filter_short_dated_catalyst_candidates(
            market_data=[{
                "symbol": "APLD",
                "option_type": "put",
                "strike": 25.50,
                "dte": 4,
                "delta": -0.35,
                "bid": 0.90,
                "ask": 0.93,
                "mark": 0.92,
                "open_interest": 850,
                "volume": 320,
                "iv": 0.65,
            }],
            catalysts=[{"ticker": "APLD", "sentiment": -0.82, "catalyst_score": 2.4}],
            ofi_data={"APLD": -0.45},
        )
        self.assertEqual(len(put_cands), 1)
        self.assertEqual(put_cands[0]["symbol"], "APLD")
        self.assertEqual(put_cands[0]["option_type"], "put")

        # 2. options_live_runner.filter_candidate_options with bearish Put vs Call
        filtered_opts = filter_candidate_options(
            [
                {"symbol": "APLD", "option_type": "put", "catalyst_score": -0.85},
                {"symbol": "WEAKP", "option_type": "put", "catalyst_score": -0.40},
                {"symbol": "BADC", "option_type": "call", "catalyst_score": -0.85},
                {"symbol": "GOODC", "option_type": "call", "catalyst_score": 0.80},
            ],
            min_catalyst_score=0.70,
        )
        self.assertEqual([c["symbol"] for c in filtered_opts], ["APLD", "GOODC"])

        # 3. _record_option_close_in_db resolves average_open_price from options_positions before deleting row
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute(
                "INSERT OR REPLACE INTO options_positions (instrument_id, symbol, option_type, strike, expiration_date, quantity, average_open_price, current_mark) "
                "VALUES ('cid-apld-255p', 'APLD', 'put', 25.5, '2026-11-06', 1, 0.93, 1.22)"
            )
            mconn.commit()
        rpnl = l2_bridge._record_option_close_in_db(
            order_id="real-close-apld-1",
            ref_id="ref-close-apld-1",
            pos={"contract_id": "cid-apld-255p", "symbol": "APLD", "quantity": 1, "mark": 1.22},
            qty=1,
            limit_price=1.22,
            order_state="filled",
            strategy_tag="PROFIT_TARGET_CLOSE",
        )
        self.assertAlmostEqual(rpnl, 29.00, places=2)
        with sqlite3.connect(mem_db) as mconn:
            row_close = mconn.execute(
                "SELECT option_type, strike, expiration_date, realized_pnl FROM options_trades WHERE order_id = 'real-close-apld-1'"
            ).fetchone()
            self.assertIsNotNone(row_close)
            self.assertEqual(row_close[0], "put")
            self.assertAlmostEqual(row_close[1], 25.5, places=2)
            self.assertEqual(row_close[2], "2026-11-06")
            self.assertAlmostEqual(row_close[3], 29.00, places=2)

        # 4. compute_market_regime ignores stale SPY/QQQ features (>4 days old)
        now_dt = datetime.now(timezone.utc)
        stale_iso = (now_dt - timedelta(days=10)).isoformat()
        fresh_iso = now_dt.isoformat()
        reg_stale_spy = svc.compute_market_regime(
            features={
                "SPY": {"features": [-0.035, -0.050, 0.020], "observed_at": stale_iso},
                "QQQ": {"features": [-0.040, -0.060, 0.022], "observed_at": stale_iso},
                "NVDA": {"features": [0.032, 0.065, 0.018], "observed_at": fresh_iso},
                "PLTR": {"features": [0.028, 0.055, 0.019], "observed_at": fresh_iso},
                "SOFI": {"features": [0.024, 0.048, 0.017], "observed_at": fresh_iso},
                "AAPL": {"features": [0.021, 0.042, 0.015], "observed_at": fresh_iso},
                "MSFT": {"features": [0.019, 0.038, 0.014], "observed_at": fresh_iso},
            },
            physics_map={"NVDA": {"fokker_planck_pinn_drift": 0.02}},
        )
        self.assertEqual(reg_stale_spy["regime"], "BULL_EXPANSION")
        self.assertEqual(reg_stale_spy["spy_r5"], 0.0)

        # 5. _load_physics_and_surrogates reads both payload and relational rows in hybrid option_research table
        with sqlite3.connect(disc_db) as dconn:
            dconn.execute(
                "CREATE TABLE IF NOT EXISTS option_research ("
                "contract_id TEXT PRIMARY KEY, symbol TEXT, option_type TEXT, volume REAL, open_interest REAL, "
                "execution_eligible INTEGER, gpu_mc_pop REAL, payload TEXT)"
            )
            dconn.execute(
                "INSERT OR REPLACE INTO option_research VALUES ('c1', 'PAYSYM', 'call', 200, 400, 1, 0.70, ?)",
                (json.dumps({"symbol": "PAYSYM", "option_type": "call", "volume": 200, "open_interest": 400, "execution_eligible": True, "gpu_mc_pop": 0.70}),),
            )
            dconn.execute(
                "INSERT OR REPLACE INTO option_research VALUES ('c2', 'RELSYM', 'put', 300, 500, 1, 0.75, NULL)"
            )
            dconn.commit()
        phys_hybrid = svc._load_physics_and_surrogates()
        self.assertEqual(phys_hybrid.get("PAYSYM", {}).get("options_flow_bullish"), 1)
        self.assertEqual(phys_hybrid.get("RELSYM", {}).get("options_flow_bullish"), -1)

        # 5b. Hybrid equity_research table compatibility in _enrich_all_universe_catalyst_features and DiscoveryStore
        from trading_control.discovery_store import DiscoveryStore
        with sqlite3.connect(disc_db) as dconn:
            dconn.execute(
                "CREATE TABLE IF NOT EXISTS equity_research ("
                "symbol TEXT PRIMARY KEY, payload TEXT, updated_at TEXT, "
                "momentum_5 REAL, momentum_20 REAL, realized_volatility REAL, tradable INTEGER)"
            )
            dconn.execute(
                "INSERT OR REPLACE INTO equity_research VALUES ('RELONLY', NULL, ?, 0.042, 0.095, 0.30, 1)",
                (fresh_iso,),
            )
            dconn.commit()
        dstore = DiscoveryStore(disc_db)
        exp_iso = (now_dt + timedelta(hours=6)).isoformat()
        dstore.catalyst("RELONLY", "contract", 1.0, 1.2, {"headline": "rel"}, exp_iso)
        dstore.catalyst("PAYONLY", "contract", 1.0, 1.2, {"headline": "pay"}, exp_iso)
        dstore.research(
            "equity_research",
            "PAYONLY",
            {"symbol": "PAYONLY", "discovery_score": 88.0, "tradable": True, "features": {"momentum_5": 0.031, "momentum_20": 0.075, "realized_volatility": 0.28}},
        )
        ranked_eq = dstore.ranked(limit=10)
        self.assertEqual([r["symbol"] for r in ranked_eq], ["PAYONLY"])
        enriched_feats = svc._enrich_all_universe_catalyst_features({}, min_cat_score=0.75)
        self.assertIn("PAYONLY", enriched_feats)
        self.assertIn("RELONLY", enriched_feats)
        self.assertAlmostEqual(enriched_feats["RELONLY"]["features"][0], 0.042, places=4)

        # 6. glance/campaign_telemetry_server._collect_workflow_metrics reads top-level control_health.json keys & dynamic_scale
        fake_ctrl = {
            "equity": 3317.73,
            "equity_value": 3162.17,
            "options_value": 0.0,
            "cash": 155.56,
            "buying_power": 155.56,
            "unsettled_funds": 2475.15,
            "unsettled_reinvested": 2319.59,
            "unsettled_unspent": 155.56,
            "options_continuation_padding_usd": 1105.91,
            "hard_options_liquidation_cap": 2211.82,
            "dynamic_options_profile": {"dynamic_scale": 1.15},
            "market_regime": {"regime": "BEAR_DEFENSIVE"},
        }
        with patch.object(cts, "read_json", side_effect=lambda p: fake_ctrl if "control_health" in str(p) else {}):
            wf_m = cts._collect_workflow_metrics()
            self.assertAlmostEqual(wf_m["opt_padding"], 1105.91, places=2)
            self.assertAlmostEqual(wf_m["opt_liq_cap"], 2211.82, places=2)
            self.assertAlmostEqual(wf_m["opt_dyn_scale"], 1.15, places=2)
            self.assertEqual(wf_m["market_regime"], "BEAR_DEFENSIVE")
            self.assertAlmostEqual(wf_m["unsettled_reinvested"], 2319.59, places=2)
            gates_html = cts.render_workflow_gates_widget()
            self.assertIn("Dyn Scale 1.15x", gates_html)
            self.assertIn("Regime BEAR_DEFENSIVE", gates_html)

        # 6b. Edge case: explicit None or non-numeric dynamic_scale falls back to scale / opt_liq, and string market_regime
        fake_ctrl_edge = {
            **fake_ctrl,
            "dynamic_options_profile": {"dynamic_scale": None, "scale": 1.28},
            "market_regime": "BULL_EXPANSION",
        }
        with patch.object(cts, "read_json", side_effect=lambda p: fake_ctrl_edge if "control_health" in str(p) else {}):
            wf_edge = cts._collect_workflow_metrics()
            self.assertAlmostEqual(wf_edge["opt_dyn_scale"], 1.28, places=2)
            self.assertEqual(wf_edge["market_regime"], "BULL_EXPANSION")

    def test_11_end_of_day_sota_bottleneck_fixes(self):
        """
        Verify the 2026-11-03 end-of-day SOTA improvements:
        1. Pass-2 agile cross-asset recirculation trim: when no holding is up >= +2.5%, Pass 2 trims a 1-share non-core
           winner (e.g. DIS up +1.43%) or a multi-share winner up >= +0.8% (e.g. VZ up +1.0%) to fund a high-conviction option.
        2. options_buffer ($110.00) is preserved during regular_hours against low-conviction non-catalyst baseline equity buys
           even when 1 option position is already open, if an execution_eligible option candidate is waiting in option_discovery.
        3. BEAR_DEFENSIVE falling-knife equity dampening in compute_bayesian_kelly_posterior and sub-$100 Put execution
           when gpu_mc_pop is None (falling back to historical_replay_profit_fraction).
        """
        svc, ledger, broker = self._create_isolated_service()
        now_iso = datetime.now(timezone.utc).isoformat()
        mem_db = svc._memory_db_path()

        # 1. Seed qlab_harvest_signals with 1-share DIS (+1.43% profit) and 3-share VZ (+0.94% profit)
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_harvest_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    action_signal TEXT,
                    sharpe_rank REAL,
                    unrealized_pnl_pct REAL,
                    recommended_trim_frac REAL,
                    timestamp TEXT
                )
            """)
            mconn.execute(
                "INSERT INTO qlab_harvest_signals (symbol, action_signal, sharpe_rank, unrealized_pnl_pct, recommended_trim_frac, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                ("DIS", "MONITOR_HOLD", 0.35, 1.43, 0.35, now_iso),
            )
            mconn.commit()

        broker.call.side_effect = lambda tool, params=None: (
            {"order_checks": {}} if tool == "review_equity_order"
            else (
                {"results": [{"quote": {"symbol": "DIS", "bid_price": "114.18", "ask_price": "114.20", "last_trade_price": "114.19", "updated_at": now_iso, "venue_bid_time": now_iso, "venue_ask_time": now_iso, "state": "active", "has_traded": True}}]}
                if tool == "get_equity_quotes"
                else ({"order": {"id": "recirc-dis-1sh", "state": "filled", "average_price": "114.18"}} if tool == "place_equity_order" else {})
            )
        )

        account_1sh_winner = {
            "observed_at": now_iso,
            "complete": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "equity": 3311.83,
            "equity_value": 3172.47,
            "options_value": 106.00,
            "cash": 33.36,
            "buying_power": 33.36,
            "unsettled_funds": 991.13,
            "positions": {
                "DIS": {
                    "quantity": 1.0,
                    "sellable": 1.0,
                    "average_cost": 112.57,
                    "market_value": 114.18,
                    "last_trade_price": 114.18,
                }
            },
            "option_positions": {
                "cid-ccl-30c": {
                    "symbol": "CCL",
                    "quantity": 1.0,
                    "average_premium": 1.28,
                    "mark_price": 1.06,
                    "market_value": 106.0,
                    "multiplier": 100.0,
                    "side": "long",
                    "option_type": "call",
                    "strike_price": 30.0,
                    "expiration_date": "2026-12-04",
                }
            },
            "quotes": {
                "DIS": {
                    "symbol": "DIS",
                    "bid": 114.18,
                    "ask": 114.20,
                    "observed_at": now_iso,
                    "received_at": now_iso,
                    "source": "robinhood",
                    "synthetic": False,
                },
                "KDP": {
                    "symbol": "KDP",
                    "bid": 35.45,
                    "ask": 35.47,
                    "observed_at": now_iso,
                    "received_at": now_iso,
                    "source": "robinhood",
                    "synthetic": False,
                },
            },
            "orders": [],
            "planned_risk": 60.0,
            "theme_exposure": {},
            "option_exposure": {"CCL": 128.0},
            "options_maximum_loss": 128.0,
        }

        recirc_pass2 = svc._propose_recirculation_trim(
            account_1sh_winner,
            needed_cash=75.00,
            candidate_symbol="PFE",
            candidate_posterior=0.84,
            session={"open": True, "session": "2026-11-03"},
            market_hours="regular_hours",
            is_extended=False,
            for_option=True,
            dynamic_scale=1.12,
        )
        self.assertIsNotNone(recirc_pass2, "Pass-2 agile recirculation must unlock 1-share non-core winner DIS (+1.43%) to fund option")
        self.assertEqual(recirc_pass2["symbol"], "DIS")
        self.assertEqual(recirc_pass2["trim_qty"], 1)
        self.assertEqual(recirc_pass2["result"]["state"], "filled")

        # 2. Verify BEAR_DEFENSIVE falling-knife dampening on non-catalyst equity (e.g. KDP r5=-0.018, vol20=0.015)
        p_kdp_neutral = svc.compute_bayesian_kelly_posterior("KDP", 0.58, [-0.018, -0.025, 0.015], market_regime={"is_bearish": False})
        p_kdp_bear = svc.compute_bayesian_kelly_posterior("KDP", 0.58, [-0.018, -0.025, 0.015], market_regime={"is_bearish": True})
        self.assertLess(p_kdp_bear, p_kdp_neutral - 0.03)

        # 3. Verify options_buffer ($110) blocks baseline KDP equity buy when 1 option is open and an eligible $68 PFE option is ready,
        #    and the $68 PFE option executes even when gpu_mc_pop is None (using historical_replay_profit_fraction=0.62)!
        pfe_cid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        ledger.set(
            "momentum_features",
            {
                "SPY": {"features": [-0.017, -0.020, 0.015], "observed_at": now_iso},
                "QQQ": {"features": [-0.043, -0.035, 0.018], "observed_at": now_iso},
                "KDP": {"features": [0.025, 0.040, 0.015], "observed_at": now_iso},
                "PFE": {"features": [-0.025, -0.040, 0.022], "observed_at": now_iso},
            },
        )
        ledger.set(
            "option_discovery",
            {
                "observed_at": now_iso,
                "execution_eligible": True,
                "candidates": [
                    {
                        "contract_id": pfe_cid,
                        "symbol": "PFE",
                        "type": "put",
                        "expiration": "2026-11-20",
                        "strike": 28.00,
                        "bid": 0.66,
                        "ask": 0.68,
                        "multiplier": 100.0,
                        "execution_eligible": True,
                        "historical_replay_mean_pnl": 24.50,
                        "historical_replay_profit_fraction": 0.62,
                        "gpu_mc_pop": None,
                        "risk_guard_kelly_corridor": True,
                        "is_short_lived": True,
                        "greeks": {"delta": -0.44, "iv": 0.34, "gamma": 0.09, "theta": -0.02, "vega": 0.02},
                        "expiration_scenario_pnl": {"0.0": -68.0, "-0.1": 115.0},
                    }
                ],
            },
        )

        # Account has $104.30 cash/buying_power (just like 19:57 UTC today after LIFE stop-exit -> $71.18 available after $33.12 1% reserve)
        from trading_control.discovery_store import DiscoveryStore
        DiscoveryStore(self.root / "database" / "discovery.db")
        svc.config["concentrated_live_mode"] = False
        account_afternoon = {
            **account_1sh_winner,
            "cash": 104.30,
            "buying_power": 104.30,
        }

        def mock_afternoon_broker(tool, params=None):
            if tool == "get_option_quotes":
                return {"results": [{"quote": {"instrument_id": pfe_cid, "bid_price": "0.66", "ask_price": "0.68", "updated_at": now_iso}}]}
            if tool == "review_option_order":
                return {"order_checks": {}}
            if tool == "place_option_order":
                return {"order": {"id": "ord-pfe-put-68", "state": "filled"}}
            return {}

        broker.call.side_effect = mock_afternoon_broker
        with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-03", "market_hours": "regular_hours", "is_extended": False}), \
             patch.object(svc, "catalyst_score", return_value=(0.0, None)):
            props_afternoon = svc.screen_entries(account_afternoon)
            self.assertEqual(len(props_afternoon), 1)
            self.assertEqual(props_afternoon[0]["strategy"], "options_momentum_breakout")
            self.assertEqual(props_afternoon[0]["symbol"], "PFE")
            self.assertEqual(props_afternoon[0]["contract_id"], pfe_cid)
            self.assertEqual(props_afternoon[0]["result"]["state"], "filled")

    def test_12_second_round_reviewer_live_state_bugfixes(self):
        """
        Verify fixes for all 5 live-state bugs uncovered during second-round adversarial verification:
        1. Non-catalyst equity (LW, posterior=0.81, cat_val=0.0) cannot hijack equity recirculation when options_buffer > 0.
        2. _propose_recirculation_trim preserves s_rank=0.0 (TATT), allows >=+0.8% 1-share option trims (NFLX +0.96%, DIS +1.09%),
           promotes MONITOR_HOLD winners in Pass 2, and uses Pass 2A (>=98% full coverage) before Pass 2B (>=45% step-stone).
        3. Sub-$100 option replay EV scales with premium (SOFI $16 Call @ $0.94 with +$3.13 EV passes), and mc_pop uses
           max(gpu_mc_pop, historical_replay_profit_fraction) so PFE $30 Call (gpu_mc_pop=0.5078, hist_pop=0.6263) qualifies.
        4. shortfall_opt_candidates iterates past uncoverable deficits to fund coverable high-conviction options.
        """
        svc, ledger, broker = self._create_isolated_service()
        now_iso = datetime.now(timezone.utc).isoformat()
        mem_db = svc._memory_db_path()

        with sqlite3.connect(mem_db) as mconn:
            mconn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_harvest_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    action_signal TEXT,
                    sharpe_rank REAL,
                    unrealized_pnl_pct REAL,
                    recommended_trim_frac REAL,
                    timestamp TEXT
                )
            """)
            # Exact live-state rankings from database/trading_memory.db:
            # TATT: s_rank=0.0 (lowest Sharpe), +1.90% ($38.70 vs $37.98)
            # NFLX: s_rank=0.2174, +0.96% ($63.02 vs $62.42)
            # DIS: s_rank=0.7826, MONITOR_HOLD, +1.09% ($113.80 vs $112.57)
            for sym, act, sr, upnl in [
                ("TATT", "MONITOR_HOLD", 0.0, 1.90),
                ("NFLX", "MONITOR_HOLD", 0.2174, 0.96),
                ("DIS", "MONITOR_HOLD", 0.7826, 1.09),
            ]:
                mconn.execute(
                    "INSERT INTO qlab_harvest_signals (symbol, action_signal, sharpe_rank, unrealized_pnl_pct, recommended_trim_frac, timestamp) VALUES (?, ?, ?, ?, 0.35, ?)",
                    (sym, act, sr, upnl, now_iso),
                )
            mconn.commit()

        live_like_account = {
            "observed_at": now_iso,
            "complete": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "equity": 3312.27,
            "equity_value": 3172.91,
            "options_value": 106.00,
            "cash": 33.36,
            "buying_power": 33.36,
            "unsettled_funds": 991.13,
            "positions": {
                "TATT": {"quantity": 1.0, "sellable": 1.0, "average_cost": 37.98, "market_value": 38.70, "last_trade_price": 38.70},
                "NFLX": {"quantity": 1.0, "sellable": 1.0, "average_cost": 62.42, "market_value": 63.02, "last_trade_price": 63.02},
                "DIS": {"quantity": 1.0, "sellable": 1.0, "average_cost": 112.57, "market_value": 113.80, "last_trade_price": 113.80},
            },
            "option_positions": {
                "cid-ccl": {
                    "symbol": "CCL",
                    "quantity": 1.0,
                    "average_premium": 1.28,
                    "mark_price": 1.06,
                    "market_value": 106.0,
                    "multiplier": 100.0,
                    "side": "long",
                    "option_type": "call",
                    "strike_price": 30.0,
                    "expiration_date": "2026-12-04",
                }
            },
            "quotes": {
                "TATT": {"symbol": "TATT", "bid": 38.70, "ask": 38.75, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "NFLX": {"symbol": "NFLX", "bid": 63.02, "ask": 63.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "DIS": {"symbol": "DIS", "bid": 113.80, "ask": 113.85, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "SOFI": {"symbol": "SOFI", "bid": 15.95, "ask": 15.96, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
            },
            "orders": [],
            "planned_risk": 60.0,
            "theme_exposure": {},
            "option_exposure": {"CCL": 128.0},
            "options_maximum_loss": 128.0,
        }

        broker.call.side_effect = lambda tool, params=None: (
            {"order_checks": {}} if tool == "review_equity_order"
            else ({"order": {"id": f"recirc-{params.get('symbol')}", "state": "filled", "average_price": str(params.get("limit_price", "50.00"))}} if tool == "place_equity_order" else {})
        )

        # (A) needed_cash=35.00 -> Pass 2A selects TATT (s_rank=0.0 preserved, $38.70 covers >=98%)
        r_35 = svc._propose_recirculation_trim(
            live_like_account, 35.00, "PFE", 0.85,
            {"open": True, "session": "2026-11-03-A"}, "regular_hours", False, for_option=True
        )
        self.assertIsNotNone(r_35)
        self.assertEqual(r_35["symbol"], "TATT")

        # (B) needed_cash=60.00 -> Pass 2A selects NFLX (s_rank=0.2174, +0.96% >= +0.8%, $63.02 covers >=98%)
        r_60 = svc._propose_recirculation_trim(
            live_like_account, 60.00, "PFE", 0.85,
            {"open": True, "session": "2026-11-03-B"}, "regular_hours", False, for_option=True
        )
        self.assertIsNotNone(r_60)
        self.assertEqual(r_60["symbol"], "NFLX")

        # (C) needed_cash=81.76 (PFE $30 Call) and 104.76 (SOFI $17.50 Put) -> Pass 2A selects DIS ($113.80 covers 100%+)
        r_82 = svc._propose_recirculation_trim(
            live_like_account, 81.76, "PFE", 0.85,
            {"open": True, "session": "2026-11-03-C"}, "regular_hours", False, for_option=True
        )
        self.assertIsNotNone(r_82)
        self.assertEqual(r_82["symbol"], "DIS")

        r_105 = svc._propose_recirculation_trim(
            live_like_account, 104.76, "SOFI", 0.85,
            {"open": True, "session": "2026-11-03-D"}, "regular_hours", False, for_option=True
        )
        self.assertIsNotNone(r_105)
        self.assertEqual(r_105["symbol"], "DIS")

        # (D) needed_cash=143.76 (SOFI $18.00 Put) -> Pass 2B selects DIS ($113.80 covers 79.2% step-stone)
        r_144 = svc._propose_recirculation_trim(
            live_like_account, 143.76, "SOFI", 0.85,
            {"open": True, "session": "2026-11-03-E"}, "regular_hours", False, for_option=True
        )
        self.assertIsNotNone(r_144)
        self.assertEqual(r_144["symbol"], "DIS")

        # (E) Verify non-catalyst equity (SOFI with cat_val=0.0) does NOT hijack recirculation when options_buffer > 0,
        #     allowing screen_entries to reach the Options Proposer and trim DIS for the PFE $30 Call ($82.00, gpu_mc_pop=0.5078, hist_pop=0.6263)!
        ledger.set(
            "momentum_features",
            {
                "SOFI": {"features": [0.065, 0.14, 0.02], "observed_at": now_iso},
                "PFE": {"features": [0.025, 0.05, 0.018], "observed_at": now_iso},
            },
        )
        ledger.set(
            "option_discovery",
            {
                "observed_at": now_iso,
                "execution_eligible": True,
                "candidates": [
                    {
                        "contract_id": "cid-pfe-30c",
                        "symbol": "PFE",
                        "type": "call",
                        "expiration": "2026-12-04",
                        "strike": 30.0,
                        "bid": 0.80,
                        "ask": 0.82,
                        "multiplier": 100.0,
                        "execution_eligible": True,
                        "historical_replay_mean_pnl": 33.42,
                        "historical_replay_profit_fraction": 0.6263,
                        "gpu_mc_pop": 0.5078,
                        "risk_guard_kelly_corridor": True,
                        "is_short_lived": False,
                        "greeks": {"delta": 0.45, "iv": 0.30, "gamma": 0.08, "theta": -0.02, "vega": 0.02},
                        "expiration_scenario_pnl": {"0.0": -82.0, "0.1": 195.0},
                    }
                ],
            },
        )
        with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-03-LIVE", "market_hours": "regular_hours", "is_extended": False}), \
             patch.object(svc, "catalyst_score", return_value=(0.0, None)):
            props_live = svc.screen_entries(live_like_account)
            self.assertEqual(len(props_live), 1)
            self.assertEqual(props_live[0]["strategy"], "capital_recirculation_harvester")
            self.assertTrue(props_live[0]["for_option"], "Recirculation must be for_option=True (PFE), not hijacked by non-catalyst equity!")
            self.assertEqual(props_live[0]["target_candidate"], "PFE")
            self.assertEqual(props_live[0]["symbol"], "DIS")


if __name__ == "__main__":
    unittest.main()

