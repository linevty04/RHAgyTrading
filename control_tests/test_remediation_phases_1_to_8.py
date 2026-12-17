import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from trading_control.accounting import risk_marks
from trading_control.discovery_store import DiscoveryStore
from trading_control.intelligence_worker import IntelligenceWorker
from trading_control.ledger import Ledger
from trading_control.risk import RiskManager, validate_quote
from trading_control.service import Controller, _normalize_source_domain
from trading_control.shadow import ShadowBook
from trading_control.types import OrderIntent, RiskDecision


class RemediationPhasesTests(unittest.TestCase):
    def _make_controller(self, tmpdir: str) -> Controller:
        root = Path(tmpdir)
        (root / "database").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        cfg = json.loads((Path(__file__).resolve().parents[1] / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        cfg["options_centric_mode"] = False
        cfg["equity_entries_enabled"] = True
        cfg["equity_unwind_mode"] = "none"
        cfg["equity_unwind_enabled"] = False
        (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return Controller(root)

    def test_phase1_fifo_reconciliation_and_partial_option_scaleout_open_status(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            mem_db = Path(tmpdir) / "database" / "trading_memory.db"
            con = sqlite3.connect(mem_db)
            con.execute(
                "CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, "
                "price REAL, order_type TEXT, status TEXT, catalyst_rationale TEXT, created_at TEXT, realized_pnl REAL)"
            )
            con.execute(
                "CREATE TABLE experimental_trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, "
                "quantity REAL, price REAL, order_type TEXT, status TEXT, created_at TEXT)"
            )
            con.execute(
                "CREATE TABLE options_trades (order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, "
                "strategy TEXT, option_type TEXT, strike REAL, expiration_date TEXT, side TEXT, "
                "position_effect TEXT, quantity INTEGER, limit_price REAL, fill_price REAL, direction TEXT, "
                "premium_total REAL, collateral_locked REAL, pop REAL, delta REAL, iv REAL, status TEXT, "
                "created_at TEXT, closed_at TEXT, realized_pnl REAL)"
            )
            # FIFO test: Buy 2 @ $10, Buy 2 @ $20, Sell 2 @ $15 -> FIFO cost is $10 (PnL = +$10.00), NOT LIFO $20 (-$10.00)
            con.execute("INSERT INTO trades VALUES ('b1', 'TEST', 'buy', 2.0, 10.0, 'limit', 'filled', 'entry', '2026-10-10T10:00:00Z', 0.0)")
            con.execute("INSERT INTO trades VALUES ('b2', 'TEST', 'buy', 2.0, 20.0, 'limit', 'filled', 'entry', '2026-10-11T10:00:00Z', 0.0)")
            con.execute("INSERT INTO trades VALUES ('s1', 'TEST', 'sell', 2.0, 15.0, 'limit', 'filled', 'exit', '2026-10-12T10:00:00Z', -10.0)")
            # Cumulative quantity heal: recorded 1.0 but broker filled 3.0
            con.execute("INSERT INTO trades VALUES ('b3', 'CELH', 'buy', 1.0, 40.0, 'limit', 'filled', 'entry', '2026-10-10T10:00:00Z', 0.0)")
            # Partial-fill-then-cancelled order: recorded 4.0 but broker cancelled after filling 2.0
            con.execute("INSERT INTO trades VALUES ('b4', 'PLTR', 'buy', 4.0, 25.0, 'limit', 'filled', 'entry', '2026-10-10T10:00:00Z', 0.0)")
            # Open 2 option contracts, partial scale-out 1 contract -> open row must remain open (closed_at IS NULL)
            con.execute(
                "INSERT INTO options_trades (order_id, ref_id, symbol, option_type, strike, expiration_date, side, position_effect, quantity, limit_price, fill_price, direction, premium_total, collateral_locked, status, created_at, closed_at, realized_pnl) "
                "VALUES ('opt-open-2', 'ref-o2', 'SOFI', 'call', 15.0, '2026-11-20', 'buy', 'open', 2, 0.50, 0.50, 'debit', -100.0, 100.0, 'filled', '2026-10-20T14:00:00Z', NULL, 0.0)"
            )
            con.commit()
            con.close()

            equity_orders = [
                {"id": "b1", "symbol": "TEST", "instrument_id": "inst-test", "side": "buy", "state": "filled", "price": "10.0", "average_price": "10.0", "quantity": "2", "cumulative_quantity": "2", "created_at": "2026-10-10T10:00:00Z", "executions": [{"id": "ex-b1", "price": "10.0", "quantity": "2", "timestamp": "2026-10-10T10:00:00Z"}]},
                {"id": "b2", "symbol": "TEST", "instrument_id": "inst-test", "side": "buy", "state": "filled", "price": "20.0", "average_price": "20.0", "quantity": "2", "cumulative_quantity": "2", "created_at": "2026-10-11T10:00:00Z", "executions": [{"id": "ex-b2", "price": "20.0", "quantity": "2", "timestamp": "2026-10-11T10:00:00Z"}]},
                {"id": "s1", "symbol": "TEST", "instrument_id": "inst-test", "side": "sell", "state": "filled", "price": "15.0", "average_price": "15.0", "quantity": "2", "cumulative_quantity": "2", "created_at": "2026-10-12T10:00:00Z", "executions": [{"id": "ex-s1", "price": "15.0", "quantity": "2", "timestamp": "2026-10-12T10:00:00Z"}]},
                {"id": "b3", "symbol": "CELH", "side": "buy", "state": "filled", "price": "40.0", "average_price": "40.0", "quantity": "3", "cumulative_quantity": "3"},
                {"id": "b4", "symbol": "PLTR", "side": "buy", "state": "cancelled", "price": "25.0", "average_price": "25.0", "quantity": "4", "cumulative_quantity": "2"},
            ]
            option_orders = [
                {
                    "id": "opt-open-2",
                    "ref_id": "ref-o2",
                    "chain_symbol": "SOFI",
                    "state": "filled",
                    "price": "0.50",
                    "quantity": "2",
                    "processed_quantity": "2",
                    "trade_value_multiplier": "100",
                    "direction": "debit",
                    "opening_strategy": "long_call",
                    "legs": [{"option_id": "cid-sofi-2", "side": "buy", "position_effect": "open", "expiration_date": "2026-11-20", "strike_price": "15.0", "option_type": "call", "executions": [{"id": "exec-o2", "price": "0.50", "quantity": "2", "timestamp": "2026-10-20T14:00:00Z"}]}],
                },
                {
                    "id": "opt-scaleout-1",
                    "ref_id": "ref-s1",
                    "chain_symbol": "SOFI",
                    "state": "filled",
                    "price": "0.80",
                    "quantity": "1",
                    "processed_quantity": "1",
                    "trade_value_multiplier": "100",
                    "direction": "credit",
                    "closing_strategy": "long_call",
                    "updated_at": "2026-10-21T15:00:00Z",
                    "legs": [{"option_id": "cid-sofi-2", "side": "sell", "position_effect": "close", "expiration_date": "2026-11-20", "executions": [{"id": "exec-s1", "price": "0.80", "quantity": "1", "timestamp": "2026-10-21T15:00:00Z"}]}],
                },
            ]
            ctrl.ledger.set("broker_realized_pnl", {"summary": {"realized_pnl": -314.70}})
            ctrl.reconcile_legacy_records(equity_orders, option_orders, positions={}, quotes={}, option_positions={})

            con = sqlite3.connect(mem_db)
            s1_pnl = con.execute("SELECT realized_pnl FROM trades WHERE order_id='s1'").fetchone()[0]
            b3_qty = con.execute("SELECT quantity FROM trades WHERE order_id='b3'").fetchone()[0]
            b4_qty = con.execute("SELECT quantity FROM trades WHERE order_id='b4'").fetchone()[0]
            open_closed_at = con.execute("SELECT closed_at FROM options_trades WHERE order_id='opt-open-2'").fetchone()[0]
            scale_pnl = con.execute("SELECT realized_pnl FROM options_trades WHERE order_id='opt-scaleout-1'").fetchone()[0]
            con.close()

            self.assertAlmostEqual(s1_pnl, 10.0, places=2)
            self.assertAlmostEqual(b3_qty, 3.0, places=2)
            self.assertAlmostEqual(b4_qty, 2.0, places=2)
            self.assertIsNone(open_closed_at)
            self.assertAlmostEqual(scale_pnl, 30.0, places=2)
            pnl_rec = ctrl.ledger.get("pnl_reconciliation")
            self.assertIsNotNone(pnl_rec)
            self.assertIn("options_realized_pnl", pnl_rec)
            self.assertIn("broker_realized_pnl", pnl_rec)

    def test_phase2_profit_ratchet_and_partial_scaleout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            # 1. At +1.0% gain (below +1.8% activation in tight/live stop mode), ratchet does NOT prematurely choke stop above cost
            m_small = {"high": 101.0, "stop": 97.80, "target": 105.20}
            ctrl._apply_rapid_profit_ratchet(m_small, 100.0, 101.0, dip_exit_pct=2.0, live_production=True)
            self.assertAlmostEqual(m_small["stop"], 97.80, places=2)

            # 2. As gain grows across tiers (+1.8%, +3.0%, +4.5%, +6.5%, +9.0%), trail_fraction WIDENS monotonically
            # while hard profit floor rises monotonically, and beta=True scales trail_fraction wider
            prev_tf = 0.0
            prev_stop = 97.80
            for peak_p in (101.8, 103.0, 104.5, 106.5, 109.0):
                m_tier = {"high": peak_p, "stop": 97.80, "target": 105.20}
                ctrl._apply_rapid_profit_ratchet(m_tier, 100.0, peak_p, dip_exit_pct=2.0, live_production=True, beta=False)
                self.assertGreater(m_tier["trail_fraction"], prev_tf)
                self.assertGreater(m_tier["stop"], prev_stop)
                prev_tf = m_tier["trail_fraction"]
                prev_stop = m_tier["stop"]
                m_beta = {"high": peak_p, "stop": 97.80, "target": 105.20}
                ctrl._apply_rapid_profit_ratchet(m_beta, 100.0, peak_p, dip_exit_pct=2.0, live_production=True, beta=True)
                self.assertGreater(m_beta["trail_fraction"], m_tier["trail_fraction"])

            # 3. Partial scale-out in monitor_protection banks 50% of whole shares at 65% of target and raises target for runner shares
            ctrl.ledger.set("protection", {"SOFI": {"high": 10.35, "stop": 9.78, "target": 10.52, "scaled_out": False, "position_id": "pid-sofi", "trail_fraction": 0.022}})
            ctrl.executor.submit = MagicMock(return_value={"state": "filled", "id": "ord-scale-1"})
            now_iso = datetime.now(timezone.utc).isoformat()
            account = {
                "equity": 3100.0,
                "buying_power": 500.0,
                "positions": {"SOFI": {"quantity": 4.0, "sellable": 4.0, "average_cost": 10.00, "market_value": 41.40, "allow_partial_scaleout": True}},
                "option_positions": {},
                "quotes": {"SOFI": {"bid": 10.35, "ask": 10.36, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}},
                "orders": [],
            }
            ctrl.quotes = MagicMock(side_effect=lambda syms: {s: account["quotes"][s] for s in syms if s in account["quotes"]})
            with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-06", "market_hours": "regular_hours", "is_extended": False}):
                proposals = ctrl.monitor_protection(account)
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0]["reason"], "scaleout")
            submitted_intent = ctrl.executor.submit.call_args[0][0]
            self.assertEqual(submitted_intent.quantity, 2)
            prot_after = ctrl.ledger.get("protection")["SOFI"]
            self.assertTrue(prot_after.get("scaled_out"))
            self.assertGreaterEqual(prot_after["stop"], 10.12)
            self.assertGreater(prot_after["target"], 10.52)

    def test_phase3_offhours_close_spread_guard_and_stale_stop_cancel_replace(self):
        now = datetime.now(timezone.utc)
        wide_offhours_q = {
            "bid": 50.00,
            "ask": 50.30,  # $0.30 spread (60 bps < 150 bps limit, but > $0.05 entry cap)
            "observed_at": now.isoformat(),
            "received_at": now.isoformat(),
            "source": "robinhood",
            "synthetic": False,
        }
        # Default (open entry) rejects > $0.05 off-hours spread
        self.assertNotEqual(validate_quote(wide_offhours_q, 60, now=now, allow_offhours=True), "")
        # Close spread guard (150 bps) accepts 60 bps off-hours spread
        self.assertEqual(validate_quote(wide_offhours_q, 60, now=now, allow_offhours=True, max_offhours_spread_bps=150.0), "")

        # Stale stop sell order (> 180s old and above bid) is cancelled and replaced in monitor_protection
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            ctrl.ledger.set("protection", {"NVO": {"high": 50.00, "stop": 49.00, "target": 52.60, "position_id": "pid-nvo", "trail_fraction": 0.06}})
            ctrl.broker.schemas = {"cancel_equity_order": {}}
            ctrl.broker.call = MagicMock(return_value={"id": "stale-ord-1", "state": "cancelled"})
            ctrl.executor.submit = MagicMock(return_value={"state": "submitted", "id": "new-stop-1"})
            stale_created = (now - timedelta(seconds=300)).isoformat()
            account = {
                "equity": 3100.0,
                "buying_power": 500.0,
                "positions": {"NVO": {"quantity": 2.0, "sellable": 2.0, "average_cost": 50.00, "market_value": 97.00}},
                "option_positions": {},
                "quotes": {"NVO": {"bid": 48.50, "ask": 48.55, "observed_at": now.isoformat(), "received_at": now.isoformat(), "source": "robinhood", "synthetic": False}},
                "orders": [{
                    "id": "stale-ord-1",
                    "symbol": "NVO",
                    "side": "sell",
                    "state": "confirmed",
                    "price": "49.00",
                    "quantity": "2",
                    "created_at": stale_created,
                }],
            }
            ctrl.quotes = MagicMock(side_effect=lambda syms: {s: account["quotes"][s] for s in syms if s in account["quotes"]})
            with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-06", "market_hours": "regular_hours", "is_extended": False}):
                proposals = ctrl.monitor_protection(account)
            ctrl.broker.call.assert_called_once_with("cancel_equity_order", {"account_number": ctrl.config["account_number"], "order_id": "stale-ord-1"})
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0]["reason"], "stop")
            # Because result state is 'submitted' (not yet 'filled'), NVO protection mark is preserved!
            self.assertIn("NVO", ctrl.ledger.get("protection"))

    def test_phase4_domain_normalization_and_sediment_neutral_hit_rate(self):
        self.assertEqual(_normalize_source_domain("https://www.Reuters.com/markets/us"), "reuters.com")
        self.assertEqual(_normalize_source_domain("feeds.finance.yahoo.com"), "finance.yahoo.com")

        import sys
        sys.path.insert(0, "c:/Projects/Trading/Options_Trading_Campaign")
        from feed_sediment_calibrator import FeedSedimentCalibrator
        with tempfile.TemporaryDirectory() as tmpdir:
            sed_db = Path(tmpdir) / "sediment.db"
            cal = FeedSedimentCalibrator(db_path=str(sed_db))
            # At 50% hit rate (5 hits, 5 misses), empirical weight is 1.00 (neutral), not 0.65 penalty
            with cal.db._get_connection() as conn:
                for i in range(10):
                    outcome = "HIT" if i < 5 else "MISS"
                    ret_v = 1.0 if i < 5 else -1.0
                    conn.execute(
                        "INSERT INTO feed_sediment VALUES (?, 'SOFI', 'neutraltest.com', 'h', '2026-10-10T10:00:00Z', '2026-10-10T10:00:00Z', 0.5, 'BULLISH', 0.8, 10.0, 1.0, '{}')",
                        (f"item-{i}",),
                    )
                    conn.execute(
                        "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) "
                        "VALUES (?, 24, '2026-10-11T10:00:00Z', 10.1, ?, ?, 0.0, 0.25, 1)",
                        (f"item-{i}", ret_v, outcome),
                    )
            profiles = cal.calibrate_source_weights()
            prof = next(p for p in profiles if p.source_domain == "neutraltest.com")
            self.assertAlmostEqual(prof.calibrated_weight, 1.0, places=2)

    def test_phase5_percentage_return_pf_and_clamped_multiday_simulation(self):
        from engine.weekend_historical_regression import WeekendHistoricalRegressionEngine, SimulatedTrade
        with tempfile.TemporaryDirectory() as tmpdir:
            eng = WeekendHistoricalRegressionEngine(trading_memory_db=Path(tmpdir) / "tm.db")
            # $500 stock losing -2% (-$10) and $10 stock winning +6% (+$0.60):
            # Dollar PF is 0.60 / 10.0 = 0.06, whereas percentage-return PF is 6.0 / 2.0 = 3.0!
            trades = [
                SimulatedTrade("EXPENSIVE", "t0", 500.0, "t1", 490.0, "stop_loss", 500.0, -10.0, -2.0, 24.0, 0.8, "sec.gov"),
                SimulatedTrade("CHEAP", "t0", 10.0, "t1", 10.6, "take_profit", 10.6, 0.60, 6.0, 24.0, 0.8, "sec.gov"),
            ]
            m_dollar = eng.calculate_performance_metrics(trades, use_return_pct=False)
            m_pct = eng.calculate_performance_metrics(trades, use_return_pct=True)
            self.assertAlmostEqual(m_dollar["profit_factor"], 0.06, places=2)
            self.assertAlmostEqual(m_pct["profit_factor"], 3.0, places=2)

            # Clamped multi-day bar simulation prevents a +50% gap bar 24h later from recording +50% on a +5% TP target
            cat = {
                "symbol": "GAP",
                "observed_at": "2026-10-10T14:00:00Z",
                "score": 0.80,
                "direction": 1.0,
                "_forward_bars": [
                    {"as_of": "2026-10-10T14:00:00Z", "close": 100.0},
                    {"as_of": "2026-10-11T16:00:00Z", "close": 150.0},
                ],
            }
            sim_unclamped = eng.simulate_trade_for_catalyst(cat, rapid_tp_pct=5.0, clamp_to_threshold=False)
            sim_clamped = eng.simulate_trade_for_catalyst(cat, rapid_tp_pct=5.0, clamp_to_threshold=True)
            self.assertGreater(sim_unclamped.return_pct, 45.0)
            self.assertLessEqual(sim_clamped.return_pct, 5.1)

    def test_phase6_posterior_upper_tail_compression_and_shadow_book_fallback_exit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            # When all boosts stack, posterior compresses smoothly below 0.96 and preserves strict ordering
            p1 = ctrl.compute_bayesian_kelly_posterior(
                "NVDA", 0.65, [0.03, 0.06, 0.02],
                quant_map={"NVDA": {"return_quantiles_05_50_95": [-0.05, 0.05, 0.15], "mean_return": 0.08}},
                qtpo_weights={"NVDA": 8.0},
                evidence_scores={"NVDA": 65.0},
                prior_edge={"NVDA": 0.05},
            )
            p2 = ctrl.compute_bayesian_kelly_posterior(
                "NVDA", 0.72, [0.04, 0.08, 0.02],
                quant_map={"NVDA": {"return_quantiles_05_50_95": [-0.05, 0.06, 0.18], "mean_return": 0.10}},
                qtpo_weights={"NVDA": 12.0},
                evidence_scores={"NVDA": 70.0},
                prior_edge={"NVDA": 0.08},
            )
            self.assertLess(p1, 0.96)
            self.assertLess(p2, 0.96)
            self.assertGreater(p2, p1)

            # ShadowBook exits 5-session-old position using last_bid even when symbol is absent from fresh quotes
            # and persists initial_cash, peak_equity, max_drawdown, cum_return_pct
            now = datetime(2026, 10, 10, 15, 0, tzinfo=timezone.utc)
            model = {"version": "sb-test-v1", "weights": [0.0], "intercept": 1.0, "mean": [0.0], "scale": [1.0]}
            ctrl.ledger.set("shadow_book:sb-test-v1", {
                "version": "sb-test-v1",
                "initial_capital": 1000.0,
                "cash": 800.0,
                "positions": {
                    "OLD": {
                        "id": "pos-old-1",
                        "symbol": "OLD",
                        "quantity": 10,
                        "entry_price": 20.0,
                        "entry_cost": 200.0,
                        "entry_at": "2026-10-01T15:00:00+00:00",
                        "session": "2026-10-01",
                        "probability": 0.70,
                        "last_bid": 21.0,
                    }
                },
                "sessions": ["2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07", "2026-10-08"],
                "closed": [],
                "entered": ["OLD:2026-10-01"],
                "created_at": "2026-10-01T15:00:00+00:00",
            })
            fresh_other = {
                "OTHER": {
                    "bid": 15.0,
                    "ask": 15.02,
                    "observed_at": now.isoformat(),
                    "received_at": now.isoformat(),
                    "source": "robinhood",
                    "synthetic": False,
                }
            }
            # C10: When OLD's own quote is absent from fresh quotes, ShadowBook defers exit instead of fabricating from stale last_bid
            sb_deferred = ShadowBook(ctrl.ledger, ctrl.config).cycle(
                model, {}, fresh_other, {"open": True, "session": "2026-10-09", "market_hours": "regular_hours"}, 1000.0, now=now
            )
            self.assertEqual(sb_deferred["completed_paper_trades"], 0)
            self.assertEqual(sb_deferred["open_paper_positions"], 1)

            # Once a fresh quote for OLD arrives, the 5-session-old position closes cleanly and persists equity metrics
            fresh_with_old = {
                **fresh_other,
                "OLD": {
                    "bid": 21.0,
                    "ask": 21.02,
                    "observed_at": now.isoformat(),
                    "received_at": now.isoformat(),
                    "source": "robinhood",
                    "synthetic": False,
                },
            }
            sb_status = ShadowBook(ctrl.ledger, ctrl.config).cycle(
                model, {}, fresh_with_old, {"open": True, "session": "2026-10-09", "market_hours": "regular_hours"}, 1000.0, now=now
            )
            self.assertEqual(sb_status["completed_paper_trades"], 1)
            self.assertEqual(sb_status["open_paper_positions"], 0)
            self.assertAlmostEqual(sb_status["cum_return_pct"], 0.98, places=2)
            saved_book = ctrl.ledger.get("shadow_book:sb-test-v1")
            self.assertIn("initial_cash", saved_book)
            self.assertIn("peak_equity", saved_book)
            self.assertIn("max_drawdown", saved_book)
            self.assertIn("cum_return_pct", saved_book)

    def test_phase8_risk_marks_persistence_counter_and_multiday_halt_self_healing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Ledger(Path(tmpdir) / "control.db")
            cfg = {"daily_loss_fraction": 0.03, "weekly_loss_fraction": 0.06, "drawdown_fraction": 0.12}
            # Sustained +4% jump confirmed over 2 regular-hours checks >=180s apart, then next-day -4.46% intraday loss triggers day_pnl halt
            risk_marks(ledger, cfg, 3000.0, "2026-11-09T15:00:00+00:00", 0.0)
            risk_marks(ledger, cfg, 3125.0, "2026-11-09T15:00:15+00:00", 0.0)
            m_conf = risk_marks(ledger, cfg, 3130.0, "2026-11-09T16:00:00+00:00", 0.0)
            self.assertAlmostEqual(m_conf["last_equity"], 3130.0, places=2)
            risk_marks(ledger, cfg, 3140.0, "2026-11-10T15:00:00+00:00", 0.0)
            m_loss = risk_marks(ledger, cfg, 3000.0, "2026-11-10T16:00:00+00:00", 0.0)
            self.assertAlmostEqual(m_loss["day_pnl"], -140.0, places=2)
            self.assertIn("day_pnl limit exceeded", ledger.get("halt", {}).get("reasons", []))

            # Multi-day stale halt self-heals on subsequent trading day once equity stabilizes without fresh intraday loss
            ledger2 = Ledger(Path(tmpdir) / "control2.db")
            for ts, eq in [
                ("2026-11-09T15:00:00+00:00", 3000.0),
                ("2026-11-09T15:01:00+00:00", 2790.0),
                ("2026-11-09T15:02:00+00:00", 2790.0),
                ("2026-11-09T15:03:00+00:00", 2790.0),
            ]:
                risk_marks(ledger2, cfg, eq, ts, 0.0)
            self.assertIsNotNone(ledger2.get("halt"))
            # C01 independent halt latches: daily breach clears on new day, weekly breach persists through same ISO week
            # (Nov 10–11) and self-heals on new ISO week (Mon Nov 16) once equity stabilizes
            for ts, eq in [
                ("2026-11-10T15:00:00+00:00", 2795.0),
                ("2026-11-11T15:00:00+00:00", 2800.0),
            ]:
                risk_marks(ledger2, cfg, eq, ts, 0.0)
            self.assertIn("risk_weekly", (ledger2.get("halt") or {}).get("active_keys", []))
            risk_marks(ledger2, cfg, 2805.0, "2026-11-16T15:00:00+00:00", 0.0)
            self.assertIsNone(ledger2.get("halt"))

    def test_phase9_is_live_runtime_config_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctrl = self._make_controller(tmpdir)
            ctrl.config["concentrated_live_mode"] = False
            self.assertFalse(ctrl._is_live_runtime())
            ctrl.config["concentrated_live_mode"] = True
            self.assertTrue(ctrl._is_live_runtime())


if __name__ == "__main__":
    unittest.main()

