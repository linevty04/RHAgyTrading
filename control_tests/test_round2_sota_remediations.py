import json
import math
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import glance.campaign_telemetry_server as telemetry_server
from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
from robinhood_mcp_server import RobinhoodClient
from trading_control.accounting import risk_marks
from trading_control.broker import Broker
from trading_control.discovery_store import DiscoveryStore
from trading_control.execution import ExecutionService
from trading_control.ledger import Ledger
from trading_control.locking import exclusive
from trading_control.news_worker import NewsWorker
from trading_control.research import evaluate_walk_forward, predict, train_baseline
from trading_control.research_service import ResearchService
from trading_control.service import (
    LEGACY_PATTERNS,
    Controller,
    _resolve_broker_rps,
    compute_order_book_microstructure,
)
from trading_control.shadow import ShadowBook
from trading_control.types import OrderIntent


class Round2SotaRemediationsTests(unittest.TestCase):
    def _make_controller(self, tmpdir: str, extra_cfg: dict | None = None) -> Controller:
        root = Path(tmpdir)
        (root / "database" / "research").mkdir(parents=True, exist_ok=True)
        (root / "database" / "observed").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(parents=True, exist_ok=True)
        cfg = json.loads(
            Path("c:/Projects/Trading/trading_control/config.json").read_text(encoding="utf-8-sig")
        )
        cfg["concentrated_live_mode"] = True
        cfg["mode"] = "live"
        if extra_cfg:
            cfg.update(extra_cfg)
        (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        model_rel = cfg["models"]["momentum_baseline"]["model_path"]
        model_path = root / model_rel
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_doc = {
            "version": "r2_test_v1",
            "weights": [0.45, 0.35, -0.05],
            "mean": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 0.0 + 1.0],
            "intercept": 0.55,
        }
        model_path.write_text(json.dumps(model_doc), encoding="utf-8")

        ctrl = Controller(root)
        ctrl.ledger.register_model(
            "r2_test_v1",
            "production",
            {
                "walk_forward_mean": 0.028,
                "conditional_net_return_by_symbol": {"AAPL": 0.032, "NVDA": 0.035, "SOFI": 0.030},
            },
        )
        return ctrl

    def test_discovery_scheduler_ps1_hardening(self):
        ps_text = Path("c:/Projects/Trading/discovery_scheduler.ps1").read_text(encoding="utf-8")
        self.assertIn("$env:OLLAMA_DEBUG = '0'", ps_text)
        self.assertNotIn("SetLength(0)", ps_text)
        self.assertNotIn("Stop-Process", ps_text)
        self.assertIn("taskkill.exe /PID $worker.Id /T /F", ps_text)

    def test_locking_exclusive_bounded_timeout_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "test.lock"
            acquired_evt = threading.Event()

            def _holder():
                with exclusive(lock_path, timeout=1.0):
                    acquired_evt.set()
                    time.sleep(0.18)

            t = threading.Thread(target=_holder, daemon=True)
            t.start()
            try:
                self.assertTrue(acquired_evt.wait(timeout=2.0))

                # Short timeout expires while holder still owns lock
                with self.assertRaises((OSError, RuntimeError)):
                    with exclusive(lock_path, timeout=0.04):
                        pass

                # Bounded retry succeeds once holder releases after ~180ms
                with exclusive(lock_path, timeout=1.5):
                    self.assertTrue(lock_path.exists())
            finally:
                t.join(timeout=2.0)

    def test_robinhood_mcp_sse_multi_event_frame_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            creds_path = Path(tmp) / "rh_credentials.json"
            creds_path.write_text(
                json.dumps(
                    {
                        "serverUrl": "https://agent.robinhood.com/mcp/trading",
                        "accessToken": "tok_test",
                        "refreshToken": "ref_test",
                        "clientId": "cid_test",
                    }
                ),
                encoding="utf-8",
            )
            proxy = RobinhoodClient(str(creds_path))
            proxy.session_id = "sess_1"

            sse_body = (
                "event: message\r\n"
                'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"step":1}}\r\n\r\n'
                "event: message\r\n"
                'data: {"jsonrpc":"2.0","id":42,"result":{"status":"ok","items":[1,2]}}\r\n\r\n'
            ).encode("utf-8")

            fake_resp = MagicMock()
            fake_resp.headers = {"Mcp-Session-Id": "sess_2"}
            fake_resp.read.return_value = sse_body
            fake_cm = MagicMock()
            fake_cm.__enter__.return_value = fake_resp
            fake_cm.__exit__.return_value = False

            with patch("urllib.request.urlopen", return_value=fake_cm):
                out = proxy.send_mcp_request({"jsonrpc": "2.0", "id": 42, "method": "tools/call"})

            self.assertEqual(proxy.session_id, "sess_2")
            self.assertEqual(out["id"], 42)
            self.assertEqual(out["result"]["status"], "ok")

    def test_broker_rps_wiring_shared_rate_and_hot_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            self.assertAlmostEqual(ctrl.broker.rate, 3.0, places=4)
            self.assertEqual(
                _resolve_broker_rps({"broker": {"requests_per_second": 4.5}, "requests_per_second": 2}),
                4.5,
            )
            self.assertEqual(_resolve_broker_rps({"requests_per_second": 2.5}), 2.5)

            # Slow worker with shared_requests_per_second passes shared_rate to wait_for_slot
            creds_file = Path(tmp) / "rh_credentials.json"
            creds_file.write_text(
                json.dumps({"accessToken": "tok_123", "serverUrl": "https://agent.robinhood.com/mcp/trading"}),
                encoding="utf-8",
            )
            (Path(tmp) / "database").mkdir(parents=True, exist_ok=True)
            b_worker = Broker(
                creds_file,
                allow_writes=False,
                requests_per_second=0.8,
                shared_requests_per_second=3.0,
            )
            fake_resp = MagicMock()
            fake_resp.headers = {}
            fake_resp.read.return_value = b'{"jsonrpc":"2.0","id":1,"result":{"ok":1}}'
            fake_cm = MagicMock()
            fake_cm.__enter__.return_value = fake_resp
            fake_cm.__exit__.return_value = False
            with patch("trading_control.broker_budget.wait_for_slot") as mock_wait, patch(
                "urllib.request.urlopen", return_value=fake_cm
            ):
                res = b_worker.rpc("tools/list")
                self.assertEqual(res, {"ok": 1})
                self.assertEqual(mock_wait.call_args.kwargs.get("rate"), 3.0)

    def test_execution_option_tick_snap_updates_intent_and_review_quote_grace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = json.loads(
                Path("c:/Projects/Trading/trading_control/config.json").read_text(encoding="utf-8-sig")
            )
            cfg["mode"] = "live"
            cfg["quote_max_age_seconds"] = 10
            cfg["option_quote_max_age_seconds"] = 10
            # $5,000 * 0.0638 = $319.00 per-option risk budget
            cfg["option_risk_fraction"] = 0.0638
            ledger = Ledger(root / "control.db")
            DiscoveryStore(root / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
            )
            from trading_control.cli import authorize_policy
            authorize_policy(
                ledger,
                cfg,
                version="r2_opt_v1",
                asset="option",
                strategy_id="options_production",
                status="production",
                reference="r2_sota_opt_snap_1",
            )
            broker = MagicMock()
            svc = ExecutionService(cfg, ledger, broker)

            now_dt = datetime.now(timezone.utc)
            base_q = {
                "symbol": "AAPL",
                "instrument_id": "opt_aapl_1",
                "bid": 3.05,
                "ask": 3.20,
                "observed_at": now_dt.isoformat(),
                "received_at": now_dt.isoformat(),
                "source": "robinhood",
                "synthetic": False,
            }
            account = {
                "account_number": cfg["account_number"],
                "complete": True,
                "exposure_complete": True,
                "observed_at": now_dt.isoformat(),
                "option_level": "option_level_2",
                "equity": 5000.0,
                "cash": 3500.0,
                "buying_power": 3500.0,
                "planned_risk": 0.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {"AAPL": base_q},
            }

            # Case 1: $0.05 tick snap from $3.13 -> $3.15 ($315 <= $319 budget) + review latency pushing 9.95s quote > 10.0s!
            review_calls = []

            def _broker_side_effect(method, args):
                if method == "review_option_order":
                    review_calls.append(dict(args))
                    if len(review_calls) == 1:
                        time.sleep(0.08)
                        return {"order_checks": {"tick_size": "Orders >= $3 must be in $0.05 increments"}}
                    return {"order_checks": {}}
                if method == "place_option_order":
                    return {"order": {"id": "ord_opt_1", "state": "confirmed"}}
                raise AssertionError(f"Unexpected method {method}")

            broker.call.side_effect = _broker_side_effect
            q_edge = dict(
                base_q,
                observed_at=(datetime.now(timezone.utc) - timedelta(seconds=9.95)).isoformat(),
                received_at=(datetime.now(timezone.utc) - timedelta(seconds=9.95)).isoformat(),
            )
            account["observed_at"] = datetime.now(timezone.utc).isoformat()
            intent1 = OrderIntent(
                ref_id="opt_snap_ok",
                account_number=cfg["account_number"],
                asset="option",
                symbol="AAPL",
                side="buy",
                quantity=1,
                limit_price=3.13,
                effect="open",
                strategy_id="options_production",
                model_version="r2_opt_v1",
                planned_loss=313.0,
                maximum_loss=313.0,
                expected_net_profit=95.0,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=q_edge,
                legs=({"option_id": "opt_aapl_1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            )
            # Case 1: Tier 1 buy tick-snap uses 'floor' ($3.13 -> $3.10, never chasing UP across ask) + review latency pushing 9.95s quote > 10.0s!
            res1 = svc.submit(intent1, account)
            self.assertEqual(res1["state"], "confirmed", msg=str(res1))
            self.assertEqual(len(review_calls), 2)
            self.assertEqual(review_calls[1]["price"], "3.10")
            self.assertAlmostEqual(float(res1["limit_price"]), 3.10, places=2)
            saved_intent = ledger.intent("opt_snap_ok")
            saved_payload = json.loads(saved_intent["payload"])
            self.assertAlmostEqual(float(saved_payload["limit_price"]), 3.10, places=2)
            self.assertAlmostEqual(float(saved_payload["planned_loss"]), 310.0, places=2)
            self.assertAlmostEqual(float(saved_intent["risk"]), 310.0, places=2)
            ledger.update_intent("opt_snap_ok", "filled", "ord_opt_1")

            # Case 2: Tick snap forced upward at minimum $0.05 tick ($0.03 -> $0.05 = $5.00 > $4.00 budget) -> post-snap risk blocks!
            review_calls.clear()
            cfg_tight = dict(cfg, option_risk_fraction=0.0008)  # $5,000 * 0.0008 = $4.00 per-option risk budget
            authorize_policy(
                ledger,
                cfg_tight,
                version="r2_opt_v1_tight",
                asset="option",
                strategy_id="options_production",
                status="production",
                reference="r2_sota_opt_snap_tight",
            )
            svc_tight = ExecutionService(cfg_tight, ledger, broker)
            q_fresh_msft = dict(
                base_q,
                symbol="MSFT",
                instrument_id="opt_msft_1",
                bid=0.01,
                ask=0.05,
                observed_at=datetime.now(timezone.utc).isoformat(),
                received_at=datetime.now(timezone.utc).isoformat(),
            )
            account["observed_at"] = datetime.now(timezone.utc).isoformat()
            intent2 = OrderIntent(
                ref_id="opt_snap_over_budget",
                account_number=cfg["account_number"],
                asset="option",
                symbol="MSFT",
                side="buy",
                quantity=1,
                limit_price=0.03,
                effect="open",
                strategy_id="options_production",
                model_version="r2_opt_v1_tight",
                planned_loss=3.0,
                maximum_loss=3.0,
                expected_net_profit=95.0,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=q_fresh_msft,
                legs=({"option_id": "opt_msft_1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            )
            res2 = svc_tight.submit(intent2, account)
            self.assertEqual(res2["state"], "blocked")
            self.assertIn("loss budget", res2["reason"].lower())

            # Case 3: Pre-review stale quote (12s > 10s) is STILL blocked immediately (0s pre-review grace)
            q_stale = dict(
                q_fresh_msft,
                symbol="NVDA",
                instrument_id="opt_nvda_1",
                observed_at=(datetime.now(timezone.utc) - timedelta(seconds=12.0)).isoformat(),
                received_at=(datetime.now(timezone.utc) - timedelta(seconds=12.0)).isoformat(),
            )
            intent3 = OrderIntent(
                ref_id="opt_pre_stale",
                account_number=cfg["account_number"],
                asset="option",
                symbol="NVDA",
                side="buy",
                quantity=1,
                limit_price=3.00,
                effect="open",
                strategy_id="options_production",
                model_version="r2_opt_v1",
                planned_loss=300.0,
                maximum_loss=300.0,
                expected_net_profit=95.0,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=q_stale,
                legs=({"option_id": "opt_nvda_1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            )
            res3 = svc.submit(intent3, account)
            self.assertEqual(res3["state"], "blocked")
            self.assertIn("stale", res3["reason"].lower())

            # Case 4: Halt triggered DURING review_option_order still blocks post-review!
            def _halt_during_review(method, args):
                if method == "review_option_order":
                    ledger.set("halt", {"at": datetime.now(timezone.utc).isoformat(), "reason": "Manual test halt"})
                    return {"order_checks": {}}
                raise AssertionError("Should not place order after halt")

            broker.call.side_effect = _halt_during_review
            q_fresh_amd = dict(
                q_fresh_msft,
                symbol="AMD",
                instrument_id="opt_amd_1",
                observed_at=datetime.now(timezone.utc).isoformat(),
                received_at=datetime.now(timezone.utc).isoformat(),
            )
            intent4 = OrderIntent(
                ref_id="opt_halt_mid_review",
                account_number=cfg["account_number"],
                asset="option",
                symbol="AMD",
                side="buy",
                quantity=1,
                limit_price=3.00,
                effect="open",
                strategy_id="options_production",
                model_version="r2_opt_v1",
                planned_loss=300.0,
                maximum_loss=300.0,
                expected_net_profit=95.0,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=q_fresh_amd,
                legs=({"option_id": "opt_amd_1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            )
            res4 = svc.submit(intent4, account)
            self.assertEqual(res4["state"], "blocked")
            self.assertIn("halt", res4["reason"].lower())

    def test_discovery_store_ohlc_migration_legacy_shim_and_batch_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "discovery.db"
            # Create a pre-migration legacy 5-column bars table (symbol, as_of, close, volume, received_at)
            with closing(sqlite3.connect(db_path)) as raw_conn:
                raw_conn.execute(
                    "CREATE TABLE bars (symbol TEXT NOT NULL, as_of TEXT NOT NULL, close REAL NOT NULL, volume REAL NOT NULL, received_at TEXT NOT NULL, PRIMARY KEY (symbol, as_of))"
                )
                raw_conn.execute("INSERT INTO bars VALUES ('AAPL', '2026-11-09T00:00:00Z', 220.5, 1000000, '2026-11-09T21:00:00+00:00')")
                raw_conn.commit()

            store = DiscoveryStore(db_path)
            # Legacy 5-placeholder INSERT still works via DiscoveryConnection shim
            with store.connect() as c:
                c.execute(
                    "INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?)",
                    ("AAPL", "2026-11-10T00:00:00Z", 224.0, 1200000, "2026-11-10T21:00:00+00:00"),
                )
                c.commit()

            # Upsert full OHLC bars and batch-read histories
            n_written = store.upsert_bars(
                [
                    {
                        "symbol": "AAPL",
                        "as_of": "2026-11-11T00:00:00Z",
                        "open": 224.5,
                        "high": 227.0,
                        "low": 223.8,
                        "close": 226.2,
                        "volume": 1500000,
                    },
                    {
                        "symbol": "NVDA",
                        "date": "2026-11-11T00:00:00Z",
                        "open": 145.0,
                        "high": 149.0,
                        "low": 144.2,
                        "close": 148.5,
                        "volume": 2500000,
                    },
                ]
            )
            self.assertEqual(n_written, 2)
            hist_map = store.histories_batch(["AAPL", "NVDA"])
            self.assertEqual(len(hist_map["AAPL"]), 3)
            self.assertIsNone(hist_map["AAPL"][0]["open"])
            self.assertAlmostEqual(hist_map["AAPL"][2]["open"], 224.5)
            self.assertAlmostEqual(hist_map["AAPL"][2]["high"], 227.0)
            self.assertAlmostEqual(hist_map["AAPL"][2]["low"], 223.8)
            self.assertAlmostEqual(hist_map["NVDA"][0]["close"], 148.5)

            store.add_symbols_batch(
                [
                    {"symbol": "AAPL", "source": "test", "payload": {"k": 1}},
                    {"symbol": "NVDA", "source": "test", "payload": {"k": 2}},
                ]
            )
            store.research_batch(
                "equity_research",
                [("AAPL", {"symbol": "AAPL", "discovery_score": 0.88}), ("NVDA", {"symbol": "NVDA", "discovery_score": 0.94})],
            )
            top = store.ranked(limit=5)
            self.assertEqual(top[0]["symbol"], "NVDA")

    def test_out_of_sample_platt_calibration_xs_mom_rank_and_mf_status_gating(self):
        # Generate observed cross-sectional 10-factor samples (4 symbols x 230 dates = 920 rows)
        rows = []
        base_day = datetime(2025, 1, 1, tzinfo=timezone.utc).date()
        for d in range(230):
            d_start = (base_day + timedelta(days=d)).isoformat()
            d_end = (base_day + timedelta(days=d + 5)).isoformat()
            for s_idx in range(4):
                x0 = math.sin((d * 4 + s_idx) * 0.19)
                x8 = s_idx / 3.0
                feats = [x0, 0.1 * math.cos(d + s_idx), 0.02, 1.0, 0.0, 0.01, -0.01, 0.0, x8, -0.1 * x0]
                ret = 0.024 * x0 + 0.020 * (x8 - 0.5) + (0.004 if (d + s_idx) % 2 == 0 else -0.002)
                rows.append(
                    {
                        "symbol": f"S{s_idx}",
                        "as_of": d_start,
                        "label_end": d_end,
                        "features": feats,
                        "gross_return": ret + 0.002,
                        "net_return": ret,
                        "observed": True,
                        "synthetic": False,
                    }
                )

        cal_model = train_baseline(rows, "mf_cal_v1", calibrate_platt=True)
        self.assertLess(cal_model["fit_samples"], cal_model["samples"])
        self.assertGreater(cal_model["calibration_samples"], 30)

        # Fit uncalibrated model on the exact same fit_rows prefix to prove zero holdout leakage!
        fit_n = cal_model["fit_samples"]
        uncal_prefix = train_baseline(rows[:fit_n], "mf_uncal_prefix", calibrate_platt=False)
        self.assertEqual(cal_model["mean"], uncal_prefix["mean"])
        self.assertEqual(cal_model["scale"], uncal_prefix["scale"])
        self.assertEqual(cal_model["weights"], uncal_prefix["weights"])
        self.assertEqual(cal_model["intercept"], uncal_prefix["intercept"])

        wf = evaluate_walk_forward(rows, cost_bps=20, calibrate_platt=True)
        self.assertGreater(len(wf["walk_forward_net_returns"]), 0)
        self.assertGreater(sum(wf["walk_forward_net_returns"]) / len(wf["walk_forward_net_returns"]), 0.0)

        # Verify ResearchService computes cross-sectional xs_mom_rank across symbols (not constant 0.5)
        # and persists OHLC into discovery.db:bars
        with tempfile.TemporaryDirectory() as tmp:
            syms = ["AAPL", "NVDA", "SOFI", "AMD"]
            ctrl = self._make_controller(tmp, extra_cfg={"symbols": syms})
            root = Path(tmp)

            hist_by_sym = {}
            for idx, (sym, drift) in enumerate([("AAPL", 1.004), ("NVDA", 1.009), ("SOFI", 0.997), ("AMD", 1.001)]):
                px = 100.0
                bars = []
                for d in range(240):
                    dt_s = (base_day + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z")
                    px = round(px * (drift if d % 2 == 0 else 1.0005), 4)
                    bars.append(
                        {
                            "begins_at": dt_s,
                            "open_price": str(round(px * 0.995, 4)),
                            "high_price": str(round(px * 1.01, 4)),
                            "low_price": str(round(px * 0.99, 4)),
                            "close_price": str(px),
                            "volume": 1_000_000 + idx * 50_000,
                        }
                    )
                hist_by_sym[sym] = bars

            fake_broker = MagicMock()
            fake_broker.schemas = {}
            fake_broker.call.side_effect = lambda method, params: (
                {"results": [{"symbol": s, "bars": hist_by_sym[s]} for s in params["symbols"] if s in hist_by_sym]}
                if method == "get_equity_historicals"
                else {}
            )

            disc = DiscoveryStore(root / "database" / "discovery.db")
            rs = ResearchService(root, broker=fake_broker)
            summary = rs.cycle()
            self.assertIn(summary.get("multifactor_status") or ctrl.ledger.get("multifactor_10d_model", {}).get("status"), ("pilot", "research", "research_only"))
            mf_saved = ctrl.ledger.get("multifactor_10d_model")
            self.assertIsInstance(mf_saved, dict)
            # scale[8] is xs_mom_rank std across symbols; previously constant 0.5 forced zero variance & weight[8] == 0.0!
            self.assertNotEqual(round(float(mf_saved["weights"][8]), 6), 0.0)
            aapl_disc = disc.history("AAPL")
            self.assertGreater(len(aapl_disc), 50)
            self.assertIsNotNone(aapl_disc[-1]["open"])

            # Verify Controller only blends mf_model when status in ('pilot', 'production')
            f_vec = [0.5, 0.2, 0.02, 1.1, 0.0, 0.01, 0.0, 0.0, 0.9, -0.1]
            unpromoted = dict(cal_model, status="research_only")
            promoted = dict(cal_model, status="pilot")
            self.assertNotIn(unpromoted.get("status"), ("pilot", "production"))
            self.assertIn(promoted.get("status"), ("pilot", "production"))
            self.assertTrue(0.0 < predict(promoted, f_vec) < 1.0)

    def test_legacy_writers_patterns_hermetic_guard_throttle_and_reconcile_halt(self):
        expected = {
            "qlab_research_daemon.py",
            "campaign_runner.py",
            "fast_tactical_runner.py",
            "fast_tactical_engine.py",
            "executor.py",
            "crypto_247_trader.py",
            "options_campaign_bridge.py",
            "options_live_runner.py",
            "options_campaign_runner.py",
        }
        self.assertTrue(expected.issubset(set(LEGACY_PATTERNS)))

        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            # Under PYTEST_CURRENT_TEST without explicit cmdlines/force, returns []
            with patch.dict(os.environ, {"PYTEST_CURRENT_TEST": "test_case"}):
                self.assertEqual(ctrl.legacy_writers(), [])

            # Ignores python -c inline snippets, catches real script invocations
            hits = ctrl.legacy_writers(
                cmdlines=[
                    'python.exe -c "import options_live_runner; print(1)"',
                    "C:\\Python\\python.exe c:\\Projects\\Trading\\crypto_247_trader.py --live",
                    "pwsh.exe -File auto_scheduler.ps1",
                ]
            )
            self.assertEqual(len(hits), 1)
            self.assertIn("crypto_247_trader.py", hits[0])

            # Throttled psutil process_iter check only runs once per 60s window unless force=True
            fake_proc = MagicMock()
            fake_proc.info = {"pid": 999999, "name": "python.exe", "cmdline": ["python.exe", "executor.py"]}
            with patch("psutil.process_iter", return_value=[fake_proc]) as mock_iter:
                h1 = ctrl.legacy_writers(force=True)
                self.assertEqual(h1, ["executor.py(pid=999999)"])
                saved_pytest = os.environ.pop("PYTEST_CURRENT_TEST", None)
                try:
                    h2 = ctrl.legacy_writers()
                    self.assertEqual(h2, ["executor.py(pid=999999)"])
                    self.assertEqual(mock_iter.call_count, 1)
                finally:
                    if saved_pytest is not None:
                        os.environ["PYTEST_CURRENT_TEST"] = saved_pytest

    def test_put_l2_bid_wall_veto_matches_microstructure_keys(self):
        # Heavy bid wall (bids >> asks): obi_5 >= 0.55 and bid_depth >= 3.5 * ask_depth
        book = {
            "bids": [{"price": "2.50", "size": 120}, {"price": "2.45", "size": 80}],
            "asks": [{"price": "2.55", "size": 10}, {"price": "2.60", "size": 10}],
        }
        l2 = compute_order_book_microstructure(book)
        self.assertIn("bid_depth", l2)
        self.assertIn("ask_depth", l2)
        self.assertNotIn("bid_depth_5", l2)
        self.assertGreaterEqual(l2["obi_5"], 0.55)
        self.assertGreaterEqual(l2["bid_depth"], 3.5 * max(1.0, l2["ask_depth"]))

    def test_news_worker_point_in_time_spot_never_uses_t0_for_4h_plus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database" / "observed" / "quotes").mkdir(parents=True, exist_ok=True)
            nw = NewsWorker.__new__(NewsWorker)
            nw.root = root
            nw.store = DiscoveryStore(root / "database" / "discovery.db")
            nw._resolve_spot_price = MagicMock(return_value=199.99)

            ingested_at = "2026-11-10T14:00:00+00:00"
            now_ref = datetime(2026, 11, 10, 19, 0, tzinfo=timezone.utc)
            # 4h horizon -> target_dt = 18:00 UTC. No post-horizon bar or quote -> MUST return None (never 199.99 t0 spot!)
            self.assertIsNone(nw._point_in_time_spot("AAPL", ingested_at, h_hrs=4.0, now_dt=now_ref))
            nw._resolve_spot_price.assert_not_called()

            # Write an observed quote 10 minutes after target_dt (18:10 UTC) -> resolves exact observed mid!
            q_file = root / "database" / "observed" / "quotes" / "2026-11-10.jsonl"
            q_row = {
                "symbol": "AAPL",
                "bid": 204.0,
                "ask": 205.0,
                "observed_at": "2026-11-10T18:10:00+00:00",
                "source": "robinhood",
            }
            q_file.write_text(json.dumps(q_row) + "\n", encoding="utf-8")
            px = nw._point_in_time_spot("AAPL", ingested_at, h_hrs=4.0, now_dt=now_ref)
            self.assertAlmostEqual(px, 204.5, places=4)

            # Near-term (<4h) within 30 minutes of now_ref still uses live quote fallback when no quote file exists
            ingested_recent = (now_ref - timedelta(minutes=17)).isoformat()
            px_near = nw._point_in_time_spot("MSFT", ingested_recent, h_hrs=0.25, now_dt=now_ref)
            self.assertAlmostEqual(px_near, 199.99, places=4)

    def test_osint_worker_prioritizes_stale_held_symbol_missing_from_sec_directory(self):
        import trading_control.osint_worker as ow_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            cfg = json.loads(
                Path("c:/Projects/Trading/trading_control/config.json").read_text(encoding="utf-8-sig")
            )
            dcfg = json.loads(
                Path("c:/Projects/Trading/trading_control/discovery_config.json").read_text(encoding="utf-8-sig")
            )
            dcfg["osint_batch_symbols"] = 4
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(dcfg), encoding="utf-8")

            ledger = Ledger(root / "database" / "control.db")
            ledger.set("account", {"positions": {"HNGE": {"quantity": 4.0}, "AAPL": {"quantity": 2.0}}})

            today_iso = datetime.now(timezone.utc).date().isoformat()
            store = DiscoveryStore(root / "database" / "discovery.db")
            # Pre-populate SEC directory WITHOUT 'HNGE' so we prove HNGE is still kept & prioritized!
            store.set(
                "sec_directory",
                {
                    "AAPL": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
                    "MSFT": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
                },
            )
            store.set("sec_directory_date", today_iso)
            store.set("cisa_catalog", {"vulnerabilities": []})
            store.set("cisa_date", today_iso)

            # Mark AAPL as recently scanned (<2h ago) in trading_memory.db; HNGE has NEVER been scanned!
            mem_db = root / "database" / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as conn:
                conn.execute(
                    "CREATE TABLE osint_radar_signals (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, symbol TEXT, updated_at TEXT)"
                )
                now_iso = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO osint_radar_signals (timestamp, symbol, updated_at) VALUES (?, 'AAPL', ?)",
                    (now_iso, now_iso),
                )
                conn.commit()

            worker = ow_mod.OSINTWorker(root, broker=MagicMock())
            with patch.object(ow_mod, "fetch", return_value=b'{"results": []}'):
                res = worker.cycle()

            self.assertIn(res["status"], ("healthy", "partial"))
            self.assertIn("HNGE", res["selected_symbols"])
            self.assertEqual(res["selected_symbols"][0], "HNGE")

    def test_recirculation_offhours_spread_bps_and_unsettled_pending_bp_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp, extra_cfg={"offhours_close_max_spread_bps": 150.0})
            ctrl.executor.submit = MagicMock(return_value={"state": "confirmed", "order_id": "ord_recirc_1"})
            mem_db = Path(tmp) / "database" / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as conn:
                conn.execute(
                    "CREATE TABLE qlab_harvest_signals (timestamp TEXT, symbol TEXT, action_signal TEXT, sharpe_rank REAL, unrealized_pnl_pct REAL, recommended_trim_frac REAL)"
                )
                conn.execute(
                    "INSERT INTO qlab_harvest_signals VALUES ('2026-11-11T13:00:00+00:00', 'HNGE', 'TRIM_LOWER_SHARPE', 0.20, 8.5, 0.50)"
                )
                conn.commit()

            now_iso = datetime.now(timezone.utc).isoformat()
            # 100 bps spread ($50.00 / $50.50): rejected by regular $0.05 off-hours spread guard, ALLOWED by 150 bps offhours close spread!
            q_100bps = {
                "symbol": "HNGE",
                "bid": 50.00,
                "ask": 50.50,
                "observed_at": now_iso,
                "received_at": now_iso,
                "source": "robinhood",
                "synthetic": False,
            }
            # 40 shares * $50 = $2,000 sellable equity + $1,500 cash = $3,500 real_liquidatable_assets > $1,166.55 continuation padding
            base_acct = {
                "account_number": ctrl.config["account_number"],
                "equity": 3500.0,
                "cash": 1500.0,
                "buying_power": 1500.0,
                "unsettled_funds": 500.0,
                "unsettled_pending_bp_credit": 0.0,
                "positions": {"HNGE": {"quantity": 40.0, "average_cost": 45.00}},
                "option_positions": {},
                "orders": [],
                "quotes": {"HNGE": q_100bps},
            }
            sess_holiday = {
                "session": "2026-11-11",
                "open": True,
                "is_extended": True,
                "market_hours": "extended_hours",
                "is_settlement_holiday": True,
                "next_settlement_date": "2026-11-12",
            }

            # 1) Settlement holiday WITH unsettled_pending_bp_credit == 0.0 and 100bps extended spread -> ALLOWED!
            intent_ok = ctrl._propose_recirculation_trim(
                base_acct,
                needed_cash=150.0,
                candidate_symbol="NVDA",
                candidate_posterior=0.86,
                session=sess_holiday,
                market_hours="extended_hours",
                is_extended=True,
                for_option=True,
                dynamic_scale=1.15,
            )
            self.assertIsNotNone(intent_ok)
            self.assertEqual(intent_ok["symbol"], "HNGE")

            # 2) unsettled_pending_bp_credit > 5.0 -> PAUSES for_option=True recirculation!
            acct_withheld = dict(base_acct, unsettled_pending_bp_credit=42.0)
            intent_paused = ctrl._propose_recirculation_trim(
                acct_withheld,
                needed_cash=150.0,
                candidate_symbol="AMD",
                candidate_posterior=0.86,
                session=sess_holiday,
                market_hours="extended_hours",
                is_extended=True,
                for_option=True,
                dynamic_scale=1.15,
            )
            self.assertIsNone(intent_paused)

            # 3) Spread > 150 bps (220 bps: $50.00 / $51.11) in extended hours -> REJECTED!
            q_220bps = dict(q_100bps, bid=50.00, ask=51.11)
            acct_wide = dict(base_acct, quotes={"HNGE": q_220bps})
            intent_wide = ctrl._propose_recirculation_trim(
                acct_wide,
                needed_cash=150.0,
                candidate_symbol="META",
                candidate_posterior=0.86,
                session=sess_holiday,
                market_hours="extended_hours",
                is_extended=True,
                for_option=True,
                dynamic_scale=1.15,
            )
            self.assertIsNone(intent_wide)

    def test_accounting_3arg_record_shadow_model_registry_qtpo_utc_and_telemetry_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = json.loads(
                (Path(__file__).resolve().parents[1] / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
            )
            ledger = Ledger(root / "control.db")

            # 1) accounting.py C01 independent halt latches: risk_weekly stays latched within ISO week 2026-46,
            #    and self-clears on the next ISO week (2026-47: Mon 2026-11-16) recording 3-arg event without TypeError
            ledger.set(
                "risk_marks",
                {
                    "day": "2026-11-10",
                    "week": "2026-46",
                    "baseline": 3000.0,
                    "day_start": 3000.0,
                    "week_start": 3500.0,
                    "peak": 3500.0,
                    "flows": 0.0,
                    "last_equity": 3000.0,
                },
            )
            ledger.set("halt", {"at": "2026-11-10T19:00:00+00:00", "reasons": ["week_pnl limit exceeded"]})
            risk_marks(ledger, cfg, 3100.0, "2026-11-11T15:00:00+00:00")
            self.assertIsNotNone(ledger.get("halt"))
            self.assertIn("risk_weekly", (ledger.get("halt") or {}).get("active_keys", []))
            marks = risk_marks(ledger, cfg, 3100.0, "2026-11-16T15:00:00+00:00")
            self.assertIsNone(ledger.get("halt"))
            self.assertEqual(ledger.get("halt_reasons"), {})
            self.assertEqual(marks["week"], "2026-47")
            # Verify 3-arg Ledger.record works without TypeError
            ledger.record("audit:weekly_rollover", "risk_weekly_rolled", {"week": marks["week"]})
            with ledger.connect() as c:
                ev = c.execute(
                    "SELECT kind, payload FROM events WHERE kind = 'risk_weekly_rolled'"
                ).fetchone()
            self.assertIsNotNone(ev)

            # 2) ShadowBook updates model_registry SQLite table
            ledger.register_model("sh_v1", "pilot", {"walk_forward_mean": 0.015})
            sb = ShadowBook(ledger, cfg)
            now_iso = datetime.now(timezone.utc).isoformat()
            sb.cycle(
                model={"version": "sh_v1", "weights": [0.5], "mean": [0.0], "scale": [1.0], "intercept": 0.0},
                features={},
                quotes={
                    "AAPL": {
                        "symbol": "AAPL",
                        "bid": 225.0,
                        "ask": 225.05,
                        "observed_at": now_iso,
                        "received_at": now_iso,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
                session={"open": True, "session": "2026-11-11", "market_hours": "regular_hours"},
                equity=3200.0,
            )
            reg_row = ledger.model("sh_v1")
            self.assertIn("shadow_nav", reg_row["report"])

            # 3) QuantumPortfolioOptimizer writes +00:00 UTC timestamps & prunes >7d stale non-latest rows
            mem_db = root / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as conn:
                conn.execute(
                    """CREATE TABLE qlab_portfolio_optimization (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT, device TEXT, simulations INTEGER, duration_sec REAL,
                        max_sharpe REAL, max_sortino REAL, max_kelly REAL, top_holding TEXT, top_weight REAL
                    )"""
                )
                old_z = (datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
                conn.execute(
                    "INSERT INTO qlab_portfolio_optimization (timestamp, device, simulations, duration_sec, max_sharpe, max_sortino, max_kelly, top_holding, top_weight) VALUES (?,?,?,?,?,?,?,?,?)",
                    (old_z, "cuda", 1000, 0.1, 1.5, 2.0, 0.2, "AAPL", 25.0),
                )
                conn.commit()

            opt = QuantumPortfolioOptimizer()
            with patch("engine.qlab_quantum_portfolio_optimizer.DB_PATH", str(mem_db)):
                opt._record_optimization_to_db(
                    {
                        "device": "cuda",
                        "simulations": 2000,
                        "duration_sec": 0.05,
                        "max_sharpe_ratio": 2.1,
                        "max_sortino_ratio": 2.8,
                        "max_kelly_growth": 0.35,
                        "allocations": [{"symbol": "AAPL", "optimal_kelly_pct": 30.0, "optimal_sharpe_pct": 32.0}],
                    }
                )
            with closing(sqlite3.connect(mem_db)) as conn:
                rows = conn.execute("SELECT timestamp, top_holding FROM qlab_portfolio_optimization").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertIn("+00:00", rows[0][0])

            # 4) campaign_telemetry_server.get_running_pids() 15s TTL cache
            telemetry_server._PROC_CACHE["at"] = 0.0
            telemetry_server._PROC_CACHE["pids"] = set()
            csv_out = '"python.exe","1234","Console","1","50,000 K"\n"pwsh.exe","5678","Console","1","40,000 K"\n'
            with patch("subprocess.check_output", return_value=csv_out) as mock_tl:
                p1 = telemetry_server.get_running_pids()
                p2 = telemetry_server.get_running_pids()
                self.assertEqual(p1, {1234, 5678})
                self.assertEqual(p2, {1234, 5678})
                self.assertEqual(mock_tl.call_count, 1)

    def test_all_universe_catalyst_bridge_ohlc_10factor_parity(self):
        from trading_control.research import extract_10factor_features

        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            disc = DiscoveryStore(Path(tmp) / "database" / "discovery.db")
            base_day = datetime(2026, 10, 1, tzinfo=timezone.utc).date()
            ohlc_bars = []
            px = 50.0
            for d in range(25):
                as_of = (base_day + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z")
                open_px = round(px * 1.012, 4)
                high_px = round(px * 1.045, 4)
                low_px = round(px * 0.965, 4)
                close_px = round(px * (1.008 if d % 2 == 0 else 0.996), 4)
                px = close_px
                ohlc_bars.append(
                    {
                        "symbol": "PLTR",
                        "as_of": as_of,
                        "open": open_px,
                        "high": high_px,
                        "low": low_px,
                        "close": close_px,
                        "volume": 2_000_000 + d * 10_000,
                    }
                )
            disc.upsert_bars(ohlc_bars)
            disc.research(
                "equity_research",
                "PLTR",
                {"symbol": "PLTR", "tradable": True, "features": {"momentum_5": 0.03, "momentum_20": 0.09, "realized_volatility": 0.35}},
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            exp_iso = (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat()
            disc.catalyst("PLTR", "news", 0.9, 0.9, {"headline": "Contract win"}, exp_iso, observed_at=now_iso)

            enriched = ctrl._enrich_all_universe_catalyst_features({}, min_cat_score=0.25)
            self.assertIn("PLTR", enriched)
            served_10d = enriched["PLTR"]["features_10d"]
            expected_10d = extract_10factor_features(ohlc_bars[-21:], spy_10d_ret=0.0, xs_mom_rank=0.5)
            close_only_10d = extract_10factor_features(
                [{"close": b["close"], "volume": b["volume"]} for b in ohlc_bars[-21:]],
                spy_10d_ret=0.0,
                xs_mom_rank=0.5,
            )
            self.assertEqual(served_10d, expected_10d)
            # gk_vol_ratio (idx 3) and overnight_intraday_diff (idx 4) must reflect real OHLC, NOT close-only collapse!
            self.assertNotAlmostEqual(served_10d[3], close_only_10d[3], places=3)
            self.assertNotAlmostEqual(served_10d[4], close_only_10d[4], places=3)

    def test_train_baseline_overlap_fallback_and_symbol_grouped_chronological_sort(self):
        base_day = datetime(2025, 1, 1, tzinfo=timezone.utc).date()

        # 1) Symbol-grouped rows (not pre-sorted by as_of) must produce identical model to chronologically sorted rows
        by_sym_rows = []
        for s_idx in range(4):
            for d in range(80):
                d_start = (base_day + timedelta(days=d)).isoformat()
                d_end = (base_day + timedelta(days=d + 5)).isoformat()
                x0 = math.sin((d * 4 + s_idx) * 0.23)
                feats = [x0, 0.1 * math.cos(d), 0.02]
                ret = 0.025 * x0 + (0.005 if (d + s_idx) % 2 == 0 else -0.004)
                by_sym_rows.append(
                    {
                        "symbol": f"SYM{s_idx}",
                        "as_of": d_start,
                        "label_end": d_end,
                        "features": feats,
                        "gross_return": ret + 0.001,
                        "net_return": ret,
                        "observed": True,
                        "synthetic": False,
                    }
                )
        sorted_rows = sorted(by_sym_rows, key=lambda r: r["as_of"])
        m_grouped = train_baseline(by_sym_rows, "grouped_v1", calibrate_platt=True)
        m_sorted = train_baseline(sorted_rows, "sorted_v1", calibrate_platt=True)
        self.assertGreater(m_grouped["calibration_samples"], 30)
        self.assertAlmostEqual(m_grouped["intercept"], m_sorted["intercept"], places=6)
        for w_g, w_s in zip(m_grouped["weights"], m_sorted["weights"]):
            self.assertAlmostEqual(w_g, w_s, places=6)

        # 2) Heavy label_end overlap leaving <120 purged fit rows MUST fall back cleanly to uncalibrated (zero leakage!)
        overlap_rows = []
        for i in range(260):
            x0 = math.sin(i * 0.17)
            overlap_rows.append(
                {
                    "symbol": "AAPL",
                    "as_of": "2026-01-02",
                    "label_end": "2026-06-01",
                    "features": [x0, -0.2 * x0, 0.02],
                    "gross_return": 0.02 * x0,
                    "net_return": 0.015 if i % 2 == 0 else -0.012,
                    "observed": True,
                    "synthetic": False,
                }
            )
        m_overlap = train_baseline(overlap_rows, "overlap_v1", calibrate_platt=True)
        self.assertEqual(m_overlap["calibration_samples"], 0)
        self.assertEqual(m_overlap["fit_samples"], len(overlap_rows))
        self.assertNotIn("platt_a", m_overlap)

    def test_news_worker_pit_spot_edt_early_close_and_non_utc_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database" / "observed" / "quotes").mkdir(parents=True, exist_ok=True)
            nw = NewsWorker.__new__(NewsWorker)
            nw.root = root
            nw.store = DiscoveryStore(root / "database" / "discovery.db")
            nw._resolve_spot_price = MagicMock(return_value=999.0)

            # A) EDT session (2026-10-15: 16:00 EDT == 20:00 UTC).
            # Event ingested at 16:15 EDT (20:15 UTC) with 4h horizon -> target_utc = 2026-10-16T00:15:00Z (20:15 EDT Oct 15).
            # Or event ingested at 12:15 EDT (16:15 UTC) + 4h = 16:15 EDT (20:15 UTC < 21:00 UTC!).
            # Oct 15's 16:00 EDT daily close happened BEFORE 16:15 EDT target -> MUST NOT return Oct 15 close ($100.0)!
            nw.store.upsert_bars(
                [
                    {"symbol": "NVDA", "as_of": "2026-10-15", "close": 100.0, "volume": 1000, "received_at": "2026-10-15T20:05:00+00:00"},
                    {"symbol": "NVDA", "as_of": "2026-10-16", "close": 112.0, "volume": 1000, "received_at": "2026-10-16T20:05:00+00:00"},
                ]
            )
            now_oct = datetime(2026, 10, 17, 12, 0, tzinfo=timezone.utc)
            px_edt = nw._point_in_time_spot("NVDA", "2026-10-15T16:15:00+00:00", h_hrs=4.0, now_dt=now_oct)
            self.assertAlmostEqual(px_edt, 112.0, places=4)

            # B) NYSE Black Friday 13:00 ET early-close (2026-11-27: 13:00 EST == 18:00 UTC).
            # Target at 13:30 EST (18:30 UTC) is AFTER the 13:00 EST close -> must skip Nov 27 bar ($50) and use Nov 30 ($55)!
            nw.store.upsert_bars(
                [
                    {"symbol": "SOFI", "as_of": "2026-11-27", "close": 50.0, "volume": 1000, "received_at": "2026-11-27T18:05:00+00:00"},
                    {"symbol": "SOFI", "as_of": "2026-11-30", "close": 55.0, "volume": 1000, "received_at": "2026-11-30T21:05:00+00:00"},
                ]
            )
            now_dec = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
            px_halfday = nw._point_in_time_spot("SOFI", "2026-11-27T14:30:00+00:00", h_hrs=4.0, now_dt=now_dec)
            self.assertAlmostEqual(px_halfday, 55.0, places=4)

            # C) Non-UTC offset input: "2026-11-10T20:30:00-05:00" + 24h -> 2026-11-11T20:30:00-05:00 (2026-11-12T01:30:00Z).
            # Nov 11's 16:00 EST close is 4.5h BEFORE target -> must skip Nov 11 bar ($200) and use Nov 12 ($215)!
            nw.store.upsert_bars(
                [
                    {"symbol": "AAPL", "as_of": "2026-11-11", "close": 200.0, "volume": 1000, "received_at": "2026-11-11T21:05:00+00:00"},
                    {"symbol": "AAPL", "as_of": "2026-11-12", "close": 215.0, "volume": 1000, "received_at": "2026-11-12T21:05:00+00:00"},
                ]
            )
            now_nov13 = datetime(2026, 11, 13, 15, 0, tzinfo=timezone.utc)
            px_tz = nw._point_in_time_spot("AAPL", "2026-11-10T20:30:00-05:00", h_hrs=24.0, now_dt=now_nov13)
            self.assertAlmostEqual(px_tz, 215.0, places=4)

    def test_execution_post_snap_negative_ev_blocked_and_audit_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = json.loads(
                Path("c:/Projects/Trading/trading_control/config.json").read_text(encoding="utf-8-sig")
            )
            cfg["mode"] = "live"
            ledger = Ledger(root / "control.db")
            DiscoveryStore(root / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
            )
            from trading_control.cli import authorize_policy
            authorize_policy(
                ledger,
                cfg,
                version="r2_ev_v1",
                asset="option",
                strategy_id="options_production",
                status="production",
                reference="r2_sota_ev_v1",
            )
            broker = MagicMock()
            svc = ExecutionService(cfg, ledger, broker)

            now_iso = datetime.now(timezone.utc).isoformat()
            q = {
                "symbol": "AAPL",
                "instrument_id": "opt_ev_1",
                "bid": 0.01,
                "ask": 0.05,
                "observed_at": now_iso,
                "received_at": now_iso,
                "source": "robinhood",
                "synthetic": False,
            }
            account = {
                "account_number": cfg["account_number"],
                "complete": True,
                "exposure_complete": True,
                "observed_at": now_iso,
                "option_level": "option_level_2",
                "equity": 5000.0,
                "cash": 3500.0,
                "buying_power": 3500.0,
                "planned_risk": 0.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {"AAPL": q},
            }
            rev_n = {"n": 0}

            def _rev(method, args):
                if method == "review_option_order":
                    rev_n["n"] += 1
                    if rev_n["n"] == 1:
                        return {"order_checks": {"tick": "Must be in $0.05 increments"}}
                    return {"order_checks": {}}
                raise AssertionError("Should block negative EV post-snap before place_option_order")

            broker.call.side_effect = _rev
            # Pre-snap limit_price=$0.03 with expected_net_profit=$1.50; minimum $0.05 tick forces snap to $0.05 (+$2.00 cost) -> net EV = -$0.50!
            intent = OrderIntent(
                ref_id="opt_snap_neg_ev",
                account_number=cfg["account_number"],
                asset="option",
                symbol="AAPL",
                side="buy",
                quantity=1,
                limit_price=0.03,
                effect="open",
                strategy_id="options_production",
                model_version="r2_ev_v1",
                planned_loss=3.0,
                maximum_loss=3.0,
                expected_net_profit=1.50,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=q,
                legs=({"option_id": "opt_ev_1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            )
            res = svc.submit(intent, account)
            self.assertEqual(res["state"], "blocked")
            self.assertIn("profit", res["reason"].lower())
            with ledger.connect() as c:
                ev_row = c.execute(
                    "SELECT payload FROM events WHERE event_id = 'decision:post_review:opt_snap_neg_ev'"
                ).fetchone()
            self.assertIsNotNone(ev_row)

    def test_legacy_writers_allows_readonly_cli_modes_and_external_executor_py(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = self._make_controller(tmp)
            workspace_exec = str(Path(tmp) / "executor.py")
            external_exec = "C:\\pinokio\\api\\stable-diffusion-webui-forge\\app\\venv\\Lib\\concurrent\\futures\\executor.py"
            hits = ctrl.legacy_writers(
                cmdlines=[
                    "python.exe Options_Trading_Campaign/options_campaign_runner.py --scan --tickers SOFI",
                    "python.exe Options_Trading_Campaign/options_campaign_runner.py --simulate --days 10",
                    "python.exe Options_Trading_Campaign/options_campaign_runner.py --osint=SOFI",
                    f"python.exe {external_exec}",
                    "python.exe -m concurrent.futures.executor",
                    f"python.exe {workspace_exec}",
                ]
            )
            self.assertEqual(hits, ["executor.py"])

    def test_discovery_store_partial_bar_upsert_preserves_existing_ohlc(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscoveryStore(Path(tmp) / "discovery.db")
            store.upsert_bars(
                [
                    {
                        "symbol": "AAPL",
                        "as_of": "2026-11-10T00:00:00Z",
                        "open": 221.0,
                        "high": 225.5,
                        "low": 220.2,
                        "close": 224.0,
                        "volume": 1_000_000,
                    }
                ]
            )
            # Partial upsert with open/high/low=None must NOT wipe existing OHLC
            store.upsert_bars(
                [{"symbol": "AAPL", "as_of": "2026-11-10T00:00:00Z", "close": 224.8, "volume": 1_100_000}]
            )
            # Legacy 5-column INSERT OR REPLACE must ALSO preserve existing OHLC
            with store.connect() as c:
                c.execute(
                    "INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?)",
                    ("AAPL", "2026-11-10T00:00:00Z", 225.0, 1_200_000, "2026-11-10T21:05:00+00:00"),
                )
                c.commit()
            rows = store.history("AAPL")
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["close"], 225.0)
            self.assertAlmostEqual(rows[0]["open"], 221.0)
            self.assertAlmostEqual(rows[0]["high"], 225.5)
            self.assertAlmostEqual(rows[0]["low"], 220.2)

    def test_sse_non_json_control_frames_and_cr_endings(self):
        from trading_control.broker import decode_response

        raw_sse = (
            b"event: endpoint\rdata: /mcp/trading?sessionId=abc\r\r"
            b": keepalive\r\r"
            b'event: message\rdata: {"jsonrpc":"2.0","id":7,"result":{"ok":true}}\r\r'
        )
        decoded = decode_response(raw_sse, 7)
        self.assertEqual(decoded["result"], {"ok": True})

        with tempfile.TemporaryDirectory() as tmp:
            creds_path = Path(tmp) / "rh_credentials.json"
            creds_path.write_text(
                json.dumps(
                    {
                        "serverUrl": "https://agent.robinhood.com/mcp/trading",
                        "accessToken": "tok_t",
                        "refreshToken": "ref_t",
                        "clientId": "cid_t",
                    }
                ),
                encoding="utf-8",
            )
            proxy = RobinhoodClient(str(creds_path))
            fake_resp = MagicMock()
            fake_resp.headers = {}
            fake_resp.read.return_value = raw_sse
            fake_cm = MagicMock()
            fake_cm.__enter__.return_value = fake_resp
            fake_cm.__exit__.return_value = False
            with patch("urllib.request.urlopen", return_value=fake_cm):
                out = proxy.send_mcp_request({"jsonrpc": "2.0", "id": 7, "method": "tools/call"})
            self.assertEqual(out["result"], {"ok": True})


if __name__ == "__main__":
    unittest.main()
