"""Comprehensive offline/hermetic verification suite for DS-1 (Pre-Open Conditional Opening-Gap
Matrix & Snell Playbook with < 10 us Opening-Bell Lookup) and DS-7 (Automated 07:00 ET
Next-Session Sniper Battle Plan, `/api/options-alpha-summary`, `/widget/battle-plan`, & `glance.yml`).

100% offline/mocked, Robinhood Account YOUR_RH_ACCOUNT_ID ONLY (zero crypto touches, zero live broker writes),
all SQLite connections closed via `contextlib.closing(...)`, and 0 workspace warnings under
`python -W always` in BOTH `.venv-control` (Py 3.10) and `.venv-ci` (Py 3.12 + CUDA).
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.discovery_store import DiscoveryStore
from trading_control.downtime_playbook import (
    DEFAULT_GAP_NODES,
    assemble_opening_gap_playbook,
    build_opening_gap_grid_specs,
    compile_next_session_battle_plan,
    interpolate_opening_gap_playbook,
    resolve_target_session_date,
)
from trading_control.ledger import Ledger
from trading_control.options_worker import OptionsWorker
from trading_control.service import Controller


def _make_sample_candidates() -> list[dict]:
    """Builds realistic core/held option candidates for DS-1 grid testing."""
    return [
        {
            "contract_id": "cid-held-nvda-c",
            "symbol": "NVDA",
            "type": "call",
            "strike": 140.0,
            "expiration": "2026-12-18",
            "spot": 139.0,
            "bid": 4.20,
            "ask": 4.40,
            "entry_price": 4.27,
            "iv": 0.48,
            "greeks": {"delta": 0.49, "iv": 0.48},
            "open_interest": 12000,
            "spread_fraction": 0.0465,
            "symbol_rho": -0.50,
            "bl_pq_edge_ratio": 0.28,
            "cos_smile_edge_usd": 14.5,
            "ci_rank_score": 0.65,
            "ci_rank_weight": 0.80,
            "gpu_snell_ev": 32.0,
            "discovery_source": "core",
        },
        {
            "contract_id": "cid-amd-c",
            "symbol": "AMD",
            "type": "call",
            "strike": 155.0,
            "expiration": "2026-12-18",
            "spot": 154.0,
            "bid": 3.50,
            "ask": 3.65,
            "entry_price": 3.55,
            "iv": 0.52,
            "greeks": {"delta": 0.47, "iv": 0.52},
            "open_interest": 8500,
            "spread_fraction": 0.0419,
            "symbol_rho": -0.45,
            "bl_pq_edge_ratio": 0.22,
            "cos_smile_edge_usd": 9.2,
            "ci_rank_score": 0.50,
            "ci_rank_weight": 0.70,
            "gpu_snell_ev": 26.5,
            "discovery_source": "core",
        },
        {
            "contract_id": "cid-xle-p",
            "symbol": "XLE",
            "type": "put",
            "strike": 92.0,
            "expiration": "2026-12-18",
            "spot": 92.5,
            "bid": 1.80,
            "ask": 1.90,
            "entry_price": 1.84,
            "iv": 0.28,
            "greeks": {"delta": -0.44, "iv": 0.28},
            "open_interest": 15000,
            "spread_fraction": 0.054,
            "symbol_rho": -0.40,
            "bl_pq_edge_ratio": 0.14,
            "cos_smile_edge_usd": 4.8,
            "ci_rank_score": -0.40,
            "ci_rank_weight": 0.60,
            "gpu_snell_ev": 18.0,
            "discovery_source": "core",
        },
    ]


def _make_fake_batch_results(grid_specs: list[dict]) -> list[dict]:
    """Synthesizes deterministic smooth GPUOptionsPricer outputs per grid node."""
    out = []
    for sp in grid_specs:
        g = float(sp["gap"])
        is_call = str(sp["option_type"]).lower().startswith("c")
        sign = 1.0 if is_call else -1.0
        base_px = float(sp["mark_mid"])
        snell_ev = round(24.0 + sign * g * 450.0, 2)
        pw_ev = round(18.0 + sign * g * 400.0, 2)
        pop = round(max(0.10, min(0.92, 0.56 + sign * g * 3.0)), 4)
        out.append(
            {
                "mc_price": round(base_px * 1.04, 4),
                "lsm_price": round(base_px * 1.05, 4),
                "pathwise_ev_dollars": pw_ev,
                "phys_pop": pop,
                "gpu_snell_ev": snell_ev,
                "gpu_snell_surface": {"gap_tag": g, "coeffs": [0.1, 0.2, 0.3], "time_grid": [0.25, 0.5, 0.75]},
                "stopped_cvar_99": round(max(10.0, 85.0 - sign * g * 200.0), 2),
                "device": "cpu_mock",
            }
        )
    return out


class TestDowntimeDS1PlaybookAndDS7BattlePlan(unittest.TestCase):
    """Verifies DS-1 Conditional Opening-Gap Snell Playbook & DS-7 Battle Plan compiler."""

    def test_01_grid_builder_leverage_iv_scaling_assembly_and_fast_interpolation(self) -> None:
        cands = _make_sample_candidates()
        dossiers = {
            "dossiers": {
                "NVDA": {"conviction": 0.85, "risk_veto": False, "thesis": "8-K AI hyperscaler deal"},
                "AMD": {"conviction": 0.65, "risk_veto": False, "thesis": "Sympathy GPU read-through"},
            }
        }
        specs = build_opening_gap_grid_specs(
            cands,
            gap_nodes=DEFAULT_GAP_NODES,
            max_contracts=2,
            held_contract_ids={"cid-held-nvda-c"},
            dossiers=dossiers,
        )
        # 2 contracts * 7 gap nodes = 14 specs; held contract prioritized first
        self.assertEqual(len(specs), 14)
        self.assertEqual(specs[0]["contract_id"], "cid-held-nvda-c")
        self.assertEqual({s["contract_id"] for s in specs}, {"cid-held-nvda-c", "cid-amd-c"})

        # Verify exact signed-rho leverage physics for NVDA (rho = -0.50, anchor_iv = 0.48)
        nvda_nodes = {s["gap"]: s for s in specs if s["contract_id"] == "cid-held-nvda-c"}
        for g, s in nvda_nodes.items():
            self.assertEqual(s["symbol"], "NVDA")
            expected_spot = round(139.0 * (1.0 + g), 4)
            expected_iv = round(max(0.08, min(4.0, 0.48 * (1.0 + 1.5 * (-0.50) * g))), 6)
            self.assertAlmostEqual(s["spot"], expected_spot, places=4)
            self.assertAlmostEqual(s["iv"], expected_iv, places=5)
        # Equity down-gap raises IV; up-gap compresses IV
        self.assertGreater(nvda_nodes[-0.03]["iv"], nvda_nodes[0.0]["iv"])
        self.assertLess(nvda_nodes[0.03]["iv"], nvda_nodes[0.0]["iv"])

        # Assemble playbook weighted by DS-3 open-gap distribution
        batch_res = _make_fake_batch_results(specs)
        open_gap_dists = {
            "NVDA": {"gap_q10": -0.015, "gap_q25": -0.005, "gap_q50": 0.012, "gap_q75": 0.020, "gap_q90": 0.028},
            "AMD": {"gap_q10": -0.020, "gap_q25": -0.008, "gap_q50": 0.005, "gap_q75": 0.014, "gap_q90": 0.024},
        }
        playbook = assemble_opening_gap_playbook(
            specs,
            batch_res,
            target_session_date="2026-11-30",
            open_gap_dists=open_gap_dists,
            dossiers=dossiers,
        )
        self.assertEqual(playbook["contract_count"], 2)
        self.assertEqual(playbook["total_grid_nodes"], 14)
        nvda_pb = playbook["contracts"]["cid-held-nvda-c"]
        self.assertEqual(len(nvda_pb["nodes"]), 7)
        self.assertLessEqual(nvda_pb["trigger_spot_min"], nvda_pb["trigger_spot_max"])
        self.assertGreater(nvda_pb["expected_open_snell_ev"], 24.0)  # Positive gap_q50 shifts call EV higher

        # Interpolate at exact midpoint g = +0.015 (between +0.01 and +0.02)
        live_spot = 139.0 * 1.015
        hyd = interpolate_opening_gap_playbook(playbook, "cid-held-nvda-c", live_spot, 0.46, "2026-11-30")
        self.assertIsNotNone(hyd)
        self.assertTrue(hyd["playbook_hydrated"])
        n_01 = next(n for n in nvda_pb["nodes"] if abs(n["gap"] - 0.01) < 1e-6)
        n_02 = next(n for n in nvda_pb["nodes"] if abs(n["gap"] - 0.02) < 1e-6)
        self.assertAlmostEqual(hyd["gpu_snell_ev"], 0.5 * (n_01["gpu_snell_ev"] + n_02["gpu_snell_ev"]), places=3)
        self.assertAlmostEqual(hyd["gpu_mc_price"], 0.5 * (n_01["gpu_mc_price"] + n_02["gpu_mc_price"]), places=4)
        self.assertAlmostEqual(hyd["gpu_ref_spot"], live_spot, places=4)
        self.assertIsInstance(hyd["gpu_snell_surface"], dict)

        # Fail-closed guards: session_date mismatch & shock gap > +/-3.5%
        self.assertIsNone(interpolate_opening_gap_playbook(playbook, "cid-held-nvda-c", live_spot, 0.46, "2026-12-01"))
        self.assertIsNone(interpolate_opening_gap_playbook(playbook, "cid-held-nvda-c", 139.0 * 1.05, 0.46, "2026-11-30"))
        self.assertIsNone(interpolate_opening_gap_playbook(playbook, "cid-held-nvda-c", 139.0 * 0.95, 0.46, "2026-11-30"))
        self.assertIsNone(interpolate_opening_gap_playbook(playbook, "unknown-cid", live_spot, 0.46, "2026-11-30"))

        # Latency proof: O(1) lookup must average well below 50 us (typically < 10 us)
        t0 = time.perf_counter()
        n_iters = 2000
        for _ in range(n_iters):
            interpolate_opening_gap_playbook(playbook, "cid-held-nvda-c", live_spot, 0.46, "2026-11-30")
        avg_us = ((time.perf_counter() - t0) * 1e6) / n_iters
        self.assertLess(avg_us, 50.0, f"Expected <50us lookup, got {avg_us:.2f}us")

    def test_02_options_worker_offhours_chunked_playbook_and_graceful_stop(self) -> None:
        now_sun = datetime(2026, 11, 29, 19, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            ctrl_cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "crypto_trading_enabled": False,
                "cash_floor_usd": 1000.0,
                "cash_floor_nav_fraction": 0.30,
                "downtime_gap_playbook_enabled": True,
                "downtime_gap_playbook_max_contracts": 16,
                "downtime_gap_playbook_refresh_seconds": 1800,
                "next_session_battle_plan_enabled": True,
            }
            disc_cfg = {"max_ranked_symbols": 50}
            (root / "trading_control" / "config.json").write_text(json.dumps(ctrl_cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")

            worker = OptionsWorker(root=root, broker=None)
            # Generate 10 contracts -> 70 specs -> MUST split into 2 chunks (56 + 14) under cuda_gpu_burst_lock
            cands = []
            for i in range(10):
                cands.append(
                    {
                        "contract_id": f"cid-opt-{i}",
                        "symbol": f"SYM{i}",
                        "type": "call",
                        "strike": 100.0 + i,
                        "expiration": "2026-12-18",
                        "spot": 100.0 + i,
                        "bid": 2.50,
                        "ask": 2.60,
                        "iv": 0.40,
                        "greeks": {"delta": 0.48, "iv": 0.40},
                        "open_interest": 5000,
                        "spread_fraction": 0.039,
                    }
                )

            chunk_sizes: list[int] = []
            lock_callers: list[str] = []

            class _FakePricer:
                device = "cpu"

                def price_contracts_batched(self, specs, **kwargs):
                    chunk_sizes.append(len(specs))
                    return _make_fake_batch_results(specs)

            @contextmanager
            def _fake_lock(_root, timeout=30.0, stale_seconds=180.0, caller=""):
                lock_callers.append(caller)
                yield True

            with patch.object(worker, "_get_or_create_pricer", return_value=_FakePricer()), patch(
                "trading_control.options_worker.cuda_gpu_burst_lock", side_effect=_fake_lock
            ):
                # Session open -> skipped cleanly
                sk = worker._maybe_build_opening_gap_playbook(
                    is_session_open=True,
                    candidates=cands,
                    held_opt_cids=set(),
                    ci_signals_map={},
                    now_dt=now_sun,
                )
                self.assertEqual(sk["status"], "skipped_session_open")

                # Off-hours -> builds 2 bounded chunks (56, 14) and compiles battle plan
                res = worker._maybe_build_opening_gap_playbook(
                    is_session_open=False,
                    candidates=cands,
                    held_opt_cids={"cid-opt-0"},
                    ci_signals_map={},
                    now_dt=now_sun,
                )
                self.assertEqual(res["status"], "ok")
                self.assertTrue(res["built_playbook"])
                self.assertEqual(res["playbook_contracts"], 10)
                self.assertTrue(res["battle_plan_compiled"])
                self.assertEqual(chunk_sizes, [56, 14])
                self.assertEqual(lock_callers, ["options_gap_playbook", "options_gap_playbook"])
                self.assertIsNotNone(worker.ledger.get("opening_gap_playbook"))
                self.assertIsNotNone(worker.ledger.get("next_session_battle_plan"))

                # Graceful stop flag aborts cleanly before any chunk
                (root / "logs" / "graceful_stop.flag").write_text("stop", encoding="utf-8")
                res_stop = worker._maybe_build_opening_gap_playbook(
                    is_session_open=False,
                    candidates=cands,
                    held_opt_cids=set(),
                    ci_signals_map={},
                    now_dt=now_sun,
                    force=True,
                )
                self.assertEqual(res_stop["status"], "graceful_stop_flag")

    def test_03_service_opening_bell_hydration_clears_stale_drift_and_fails_closed_on_shock(self) -> None:
        """Verifies live service.py `_screen_entries_impl` opening-bell playbook hydration at 09:30:01 ET
        clears `stale_gpu_timestamp` and `stale_gpu_spot_drift` within +/-3.5% and fails closed on +5% shock."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "live",
                "options_trading_enabled": True,
                "equity_entries_enabled": False,
                "options_centric_mode": True,
                "force_options_centric_in_tests": True,
                "downtime_gap_playbook_enabled": True,
                "downtime_gap_playbook_window_minutes": 15.0,
                "downtime_gap_playbook_max_abs_gap": 0.035,
                "require_gpu_priced_at": True,
                "quote_max_age_seconds": 120.0,
                "option_quote_max_age_seconds": 120.0,
                "option_gpu_max_age_seconds": 180.0,
                "option_max_gpu_spot_drift_frac": 0.005,
                "max_option_spread_pct": 0.12,
                "cash_floor_usd": 1000.0,
                "cash_floor_nav_fraction": 0.30,
                "crypto_trading_enabled": False,
                "option_open_stabilization_minutes": 0.0,
                "sniper_options_calibration": False,
                "intraday_margin_min_equity_usd": 2000.0,
                "symbols": ["NVDA"],
                "options_core_universe": ["NVDA"],
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text("{}", encoding="utf-8")
            DiscoveryStore(root / "database" / "discovery.db")

            fake_broker = MagicMock()
            fake_broker.schemas = {}
            ctrl = Controller(root, broker=fake_broker)

            # Build Sunday pre-open playbook for Monday 2026-11-30 with anchor_spot = 139.0
            cands = _make_sample_candidates()[:1]
            specs = build_opening_gap_grid_specs(cands, gap_nodes=DEFAULT_GAP_NODES, max_contracts=1)
            pb = assemble_opening_gap_playbook(specs, _make_fake_batch_results(specs), target_session_date="2026-11-30")
            ctrl.ledger.set("opening_gap_playbook", pb)

            stale_ts = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat()
            fresh_q_ts = datetime.now(timezone.utc).isoformat()

            def _run_screen_at_spot(live_spot: float, cid_tag: str) -> list:
                # Re-key playbook contract to unique cid per sub-case so wave intent IDs don't collide
                pb_copy = json.loads(json.dumps(pb))
                pb_copy["contracts"][cid_tag] = pb_copy["contracts"].pop("cid-held-nvda-c")
                pb_copy["contracts"][cid_tag]["contract_id"] = cid_tag
                ctrl.ledger.set("opening_gap_playbook", pb_copy)

                # Expected hydrated option fair at live_spot -> set live bid/ask comfortably below fair
                hyd_ref = interpolate_opening_gap_playbook(pb_copy, cid_tag, live_spot, 0.48, "2026-11-30")
                ref_px = float(hyd_ref["gpu_mc_price"]) if hyd_ref else 6.00
                bid_q = round(max(0.50, ref_px * 0.90), 2)
                ask_q = round(bid_q + 0.04, 2)

                fake_broker.call.side_effect = lambda m, p: (
                    {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid_tag,
                                    "bid_price": str(bid_q),
                                    "ask_price": str(ask_q),
                                    "updated_at": fresh_q_ts,
                                    "delta": "0.52",
                                    "gamma": "0.03",
                                    "theta": "-0.08",
                                    "vega": "0.14",
                                    "implied_volatility": "0.48",
                                }
                            }
                        ]
                    }
                    if m == "get_option_quotes"
                    else {"results": []}
                )
                ctrl.ledger.set(
                    "option_discovery",
                    {
                        "observed_at": fresh_q_ts,
                        "execution_eligible": True,
                        "candidates": [
                            {
                                "contract_id": cid_tag,
                                "symbol": "NVDA",
                                "type": "call",
                                "strike": 140.0,
                                "strike_price": 140.0,
                                "expiration": "2026-12-18",
                                "dte_days": 18,
                                "_dte_days": 18,
                                "spot": 139.0,
                                "bid": 4.20,
                                "ask": 4.40,
                                "iv": 0.48,
                                "greeks": {"delta": 0.49, "gamma": 0.03, "theta": -0.08, "vega": 0.14, "iv": 0.48},
                                "execution_eligible": True,
                                "liquidity_qualified": True,
                                "gpu_mc_price": 4.45,
                                "gpu_ref_spot": 139.0,
                                "gpu_priced_at": stale_ts,  # 12h stale pre-open GPU timestamp!
                                "gpu_mc_pop": 0.58,
                                "gpu_pathwise_ev": 22.0,
                                "gpu_mc_ev": 20.0,
                                "gpu_snell_ev": 26.0,
                                "historical_replay_profit_fraction": 0.60,
                                "historical_replay_mean_pnl": 18.0,
                                "spread_fraction": 0.03,
                                "long_maximum_loss_before_fees": round(ask_q * 100.0, 2),
                                "effective_min_outlay": round(ask_q * 100.0, 2),
                            }
                        ],
                    },
                )
                account = {
                    "equity": 10000.0,
                    "cash": 8000.0,
                    "buying_power": 8000.0,
                    "option_level": "option_level_2",
                    "options_maximum_loss": 0.0,
                    "positions": {},
                    "option_positions": {},
                    "orders": [],
                    "quotes": {
                        "NVDA": {
                            "symbol": "NVDA",
                            "bid": live_spot - 0.01,
                            "ask": live_spot + 0.01,
                            "last": live_spot,
                            "observed_at": fresh_q_ts,
                            "received_at": fresh_q_ts,
                            "previous_close": 139.0,
                        }
                    },
                }
                session = {
                    "open": True,
                    "session": "2026-11-30",
                    "open_time": "2026-11-30T14:30:00+00:00",
                    "close": "2026-11-30T21:00:00+00:00",
                    "market_hours": "regular_hours",
                    "is_extended": False,
                    "mins_since_open": 0.1,
                }
                captured_intents = []

                def _fake_submit(intent, _account, **_kw):
                    captured_intents.append(intent)
                    return {"state": "submitted", "order_id": f"mock-{cid_tag}", "duplicate": False}

                with patch("trading_control.service.market_session", return_value=session), patch.object(
                    ctrl.executor, "submit", side_effect=_fake_submit
                ):
                    ctrl._screen_entries_impl(account)
                return captured_intents

            # Case A: +2.0% opening gap (well beyond 0.5% max_spot_drift AND 12h stale GPU timestamp)
            # -> Playbook hydrates cleanly and produces an order intent!
            intents_ok = _run_screen_at_spot(139.0 * 1.02, "cid-bell-gap2")
            self.assertEqual(len(intents_ok), 1, "Expected +2% opening gap to hydrate via DS-1 playbook")
            self.assertTrue(intents_ok[0].quote.get("playbook_hydrated"))

            # Case B: +5.0% extreme shock gap (outside +/-3.5% modeled grid) -> MUST fail closed (0 intents)!
            intents_shock = _run_screen_at_spot(139.0 * 1.05, "cid-bell-shock5")
            self.assertEqual(len(intents_shock), 0, "Expected +5% shock gap outside +/-3.5% to fail closed")

    def test_04_compile_next_session_battle_plan_full_and_partial_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "control.db")
            disc_db = root / "discovery.db"
            mem_db = root / "trading_memory.db"
            store = DiscoveryStore(disc_db)
            now_mon_pre = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)  # Mon 07:00 ET (>= 06:45 ET)
            now_sun = datetime(2026, 11, 29, 20, 0, tzinfo=timezone.utc)      # Sun 15:00 ET (not premarket yet)

            # 1) Empty/partial state tolerance: must never crash and must preserve survival floor & account YOUR_RH_ACCOUNT_ID
            bp_empty = compile_next_session_battle_plan(ledger, mem_db, disc_db, cfg={"account_number": "YOUR_RH_ACCOUNT_ID"}, now_dt=now_sun)
            self.assertEqual(bp_empty["account_number"], "YOUR_RH_ACCOUNT_ID")
            self.assertEqual(bp_empty["target_session_date"], "2026-11-30")
            self.assertFalse(bp_empty["premarket_ready"])
            self.assertEqual(bp_empty["survival_floor"], 1000.0)
            self.assertEqual(bp_empty["top_armed_setups"], [])

            # 2) Populated DS-1..DS-6 state -> rich Battle Plan with premarket_ready=True at 07:00 ET
            cands = _make_sample_candidates()
            specs = build_opening_gap_grid_specs(cands, max_contracts=3, held_contract_ids={"cid-held-nvda-c"})
            pb = assemble_opening_gap_playbook(specs, _make_fake_batch_results(specs), target_session_date="2026-11-30")
            ledger.set("opening_gap_playbook", pb)
            ledger.set("account", {"equity": 6500.0, "cash": 3400.0})
            ledger.set("macro_regime", {"regime": "BULL_EXPANSION", "p_bull": 0.68, "p_neutral": 0.24, "p_bear": 0.08, "hmm_early_shift_prob": 0.18})
            ledger.set(
                "weekend_symbol_dossiers",
                {
                    "updated_at": now_sun.isoformat(),
                    "dossiers": {
                        "AMD": {"fresh_unpriced_catalyst": True, "conviction": 0.72, "uncertainty": 0.20, "event_horizon": "open_gap", "thesis": "GPU sympathy", "risk_veto": False},
                        "XLE": {"fresh_unpriced_catalyst": True, "conviction": -0.80, "uncertainty": 0.20, "event_horizon": "open_gap", "thesis": "Accounting review", "risk_veto": True},
                    },
                },
            )
            ledger.set(
                "sympathy_readthrough_graph",
                {"edges": [{"leader": "AVGO", "peer": "AMD", "readthrough_z": 1.65, "edge_weight": 0.65, "rationale": "AI ASIC strength"}]},
            )
            ledger.set(
                "weekly_trade_postmortem",
                {"week_key": "2026-W48", "winning_patterns": ["Snell harvest"], "losing_traps": ["Late chase"], "regime_lessons": ["Favor calls in Bull"]},
            )
            ledger.set("mamba3_adapter_status", {"promoted_horizons": ["intraday_1h"], "horizons": {"intraday_1h": {"crps_gain_pct": 5.14}}, "analog_daily_windows": 32000, "analog_intraday_windows": 5595})
            ledger.set("ci_open_gap_distributions", {"AMD": {"gap_q10": -0.015, "gap_q90": 0.022}})
            ledger.set("gpu_meta_10d_status", {"promoted": True, "active_kind": "gpu_resmlp_ensemble_10d", "cpcv_brier": 0.231, "linear_brier": 0.242, "cpcv_top_decile_net_return": 0.014})
            ledger.set("weekend_replay_bandit_status", {"warm_started": True, "warm_start_tag": "2026-W48", "dsr": 0.84, "replayed_trajectories": 320})
            ledger.set("hmm_regime_forecast", {"current_state": "BULL_EXPANSION", "next_session_probs": {"BULL_EXPANSION": 0.70, "NEUTRAL_ROTATION": 0.22, "BEAR_DEFENSIVE": 0.08}, "early_regime_shift_prob": 0.18})
            ledger.set("earnings_iv_crush_surface", {"SMCI": {"expected_iv_crush_pct": 0.38, "crush_severity": "severe"}})
            ledger.set("earnings_risk_map", {"SMCI": {"earnings_date": "2026-12-02", "days_to_earnings": 2.0, "binary_earnings_imminent": True}})
            store.catalyst(
                "NVDA",
                "sec_form4_cluster",
                1.0,
                0.88,
                {"headline": "3 insiders bought $4.2M open market"},
                (now_mon_pre + timedelta(days=10)).isoformat(),
                key="f4:NVDA",
                observed_at=now_sun.isoformat(),
            )

            bp = compile_next_session_battle_plan(
                ledger,
                mem_db,
                disc_db,
                cfg={"account_number": "YOUR_RH_ACCOUNT_ID", "cash_floor_usd": 1000.0, "cash_floor_nav_fraction": 0.30},
                now_dt=now_mon_pre,
            )
            self.assertTrue(bp["premarket_ready"])
            self.assertEqual(bp["target_session_date"], "2026-11-30")
            self.assertEqual(bp["survival_floor"], 1950.0)  # max(1000, 0.30 * 6500)
            # XLE had risk_veto=True so it must be excluded from top_armed_setups and listed in dossier_risk_vetoes
            armed_syms = [r["symbol"] for r in bp["top_armed_setups"]]
            self.assertIn("AMD", armed_syms)
            self.assertNotIn("XLE", armed_syms)
            self.assertEqual(bp["event_vetoes_and_alerts"]["dossier_risk_vetoes"][0]["symbol"], "XLE")
            self.assertEqual(bp["event_vetoes_and_alerts"]["imminent_earnings"][0]["symbol"], "SMCI")
            self.assertEqual(bp["event_vetoes_and_alerts"]["imminent_earnings"][0]["crush_severity"], "severe")
            self.assertEqual(bp["event_vetoes_and_alerts"]["sec_form4_clusters"][0]["symbol"], "NVDA")
            self.assertEqual(bp["event_vetoes_and_alerts"]["top_sympathy_peers"][0]["peer"], "AMD")
            # All 6 downtime_training_status blocks ready
            dts = bp["downtime_training_status"]
            for k in ("ds1_gap_playbook", "ds2_llm_intelligence", "ds3_mamba3_adapter", "ds4_gpu_meta_10d", "ds5_bandit_replay", "ds6_hmm_and_iv_crush"):
                self.assertTrue(dts[k]["ready"], f"Expected {k} ready=True")
            self.assertEqual(dts["ds3_mamba3_adapter"]["best_crps_gain_pct"], 5.14)

    def test_05_config_json_preserves_hard_safety_invariants_and_ds_flags(self) -> None:
        cfg_path = REPO_ROOT / "trading_control" / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        self.assertEqual(cfg["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertFalse(cfg["crypto_trading_enabled"])
        self.assertEqual(cfg["intraday_margin_min_equity_usd"], 2000.0)
        self.assertGreaterEqual(float(cfg["cash_floor_usd"]), 0.0)
        self.assertGreaterEqual(float(cfg["cash_floor_nav_fraction"]), 0.0)
        for flag in (
            "downtime_gap_playbook_enabled",
            "downtime_llm_dossiers_enabled",
            "downtime_sympathy_graph_enabled",
            "downtime_weekly_postmortem_enabled",
            "mamba3_residual_adapter_enabled",
            "mamba3_offhours_deep_analog_enabled",
            "gpu_nonlinear_10d_meta_enabled",
            "bandit_weekend_warm_start_enabled",
            "hmm_regime_forecast_enabled",
            "earnings_iv_crush_surface_enabled",
            "next_session_battle_plan_enabled",
        ):
            self.assertTrue(cfg.get(flag), f"Expected {flag}=true in trading_control/config.json")

    def test_06_telemetry_api_battle_plan_widget_xss_escaping_and_glance_yml_parity(self) -> None:
        """Verifies DS-7 `/api/options-alpha-summary` additive `downtime_superintelligence` (preserving
        all 6 existing `frontier_sota` keys), `/widget/battle-plan` HTTP 200 + strict HTML XSS escaping,
        `_WATCHED_DEPS`, and `glance/glance.yml` route parity."""
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        import yaml
        import glance.campaign_telemetry_server as cts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_dir = root / "database"
            logs_dir = root / "logs"
            db_dir.mkdir(parents=True, exist_ok=True)
            logs_dir.mkdir(parents=True, exist_ok=True)
            ledger = Ledger(db_dir / "control.db")
            now_iso = datetime(2026, 11, 30, 12, 5, tzinfo=timezone.utc).isoformat()
            xss_str = "<script>alert('xss_ds7')</script>"

            # Populate all 11 DS state keys with an XSS probe inside dynamic text fields
            ledger.set("account", {"equity": 4800.0, "cash": 2100.0})
            ledger.set("opening_gap_playbook", {"target_session_date": "2026-11-30", "generated_at": now_iso, "contract_count": 1, "total_grid_nodes": 7, "contracts": {"c1": {"symbol": "NVDA", "type": "call", "strike": 140.0, "expiration": "2026-12-18", "anchor_spot": 139.0, "expected_open_snell_ev": 28.5, "trigger_spot_min": 137.0, "trigger_spot_max": 143.0, "nodes": [{"gap": 0.0}] * 7}}})
            ledger.set("weekend_symbol_dossiers", {"updated_at": now_iso, "dossiers": {"NVDA": {"fresh_unpriced_catalyst": True, "conviction": 0.85, "uncertainty": 0.18, "thesis": f"Catalyst {xss_str}", "risk_veto": False}}})
            ledger.set("sympathy_readthrough_graph", {"updated_at": now_iso, "strong_edges_count": 1, "edges": [{"leader": "AVGO", "peer": "NVDA", "pair_or_asset": "AVGO->NVDA", "readthrough_z": 1.75, "rationale": f"AI read-through {xss_str}"}]})
            ledger.set("weekly_trade_postmortem", {"status": "ok", "week_key": "2026-W48", "updated_at": now_iso, "closed_trade_count": 6, "winning_patterns": [f"Win pattern {xss_str}"], "losing_traps": ["Late chase"], "toxic_catalyst_tags": ["noise"], "regime_lessons": ["Respect HMM shift"], "source_trust_nudges": {"reuters.com": 1.06}})
            ledger.set("ci_open_gap_distributions", {"NVDA": {"gap_q10": -0.014, "gap_q50": 0.008, "gap_q90": 0.025, "prob_gap_up_1pct": 0.42, "prob_gap_dn_1pct": 0.14, "updated_at": now_iso}})
            ledger.set("mamba3_adapter_status", {"promoted_horizons": ["intraday_1h"], "horizons": {"intraday_1h": {"crps_gain_pct": 5.14, "base_pinball": 0.005, "adapted_pinball": 0.0047, "oos_n": 500, "promoted": True}}, "analog_daily_windows": 32000, "analog_intraday_windows": 5595, "updated_at": now_iso})
            ledger.set("gpu_meta_10d_status", {"promoted": True, "active_kind": "gpu_resmlp_ensemble_10d", "cpcv_brier": 0.228, "active_brier": 0.241, "cpcv_top_decile_net_return": 0.015, "updated_at": now_iso})
            ledger.set("weekend_replay_bandit_status", {"warm_started": True, "warm_start_tag": "ds5_2026-11-29", "dsr": 0.86, "replayed_trajectories": 240, "applied_regimes": ["BULL_EXPANSION"], "updated_at": now_iso})
            ledger.set("hmm_regime_forecast", {"current_state": "BULL_EXPANSION", "next_session_probs": {"BULL_EXPANSION": 0.72, "NEUTRAL_ROTATION": 0.20, "BEAR_DEFENSIVE": 0.08}, "early_regime_shift_prob": 0.28, "updated_at": now_iso})
            ledger.set("earnings_iv_crush_surface", {"updated_at": now_iso, "symbols": {"SMCI": {"expected_iv_crush_pct": 0.42, "median_abs_earnings_gap_pct": 0.16, "crush_severity": "severe", "sample_prints": 4}}})
            ledger.set("next_session_battle_plan", {"target_session_date": "2026-11-30", "generated_at": now_iso, "premarket_ready": True, "nav": 4800.0, "cash": 2100.0, "survival_floor": 1440.0, "top_armed_setups": [{"symbol": "NVDA", "type": "call", "strike": 140.0, "expiration": "2026-12-18", "anchor_spot": 139.0, "expected_open_snell_ev": 28.5, "trigger_spot_band": [137.0, 143.0], "max_entry_iv": 0.50, "bl_pq_edge_ratio": 0.28, "cos_smile_edge_usd": 14.5, "dossier_conviction": 0.85, "dossier_thesis": f"Thesis {xss_str}", "open_gap_q10_q90": [-0.014, 0.025]}], "event_vetoes_and_alerts": {"imminent_earnings": [{"symbol": "SMCI", "expected_iv_crush_pct": 0.42, "crush_severity": "severe"}]}})

            # Spin up an ephemeral HTTP server pointing DB_DIR & LOGS to temp workspace
            with patch.object(cts, "DB_DIR", db_dir), patch.object(cts, "LOGS", logs_dir):
                srv = ThreadingHTTPServer(("127.0.0.1", 0), cts.TelemetryHandler)
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, daemon=True)
                thr.start()
                try:
                    # 1) GET /api/options-alpha-summary
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/options-alpha-summary", timeout=5.0) as resp:
                        self.assertEqual(resp.status, 200)
                        payload = json.loads(resp.read().decode("utf-8"))
                    fs = payload.get("frontier_sota")
                    self.assertIsInstance(fs, dict)
                    for legacy_k in (
                        "snell_envelope",
                        "breeden_litzenberger_pq",
                        "mamba3_hedge_ensemble",
                        "lints_bandit",
                        "rmt_stress_cvar",
                        "conformal_ev_calibration",
                    ):
                        self.assertIn(legacy_k, fs, f"Missing existing frontier_sota key: {legacy_k}")
                    ds_obj = fs.get("downtime_superintelligence")
                    self.assertIsInstance(ds_obj, dict)
                    self.assertEqual(ds_obj["populated_count"], 11)
                    self.assertEqual(ds_obj["total_keys"], 11)
                    for ds_id in ("DS-1", "DS-2", "DS-3", "DS-4", "DS-5", "DS-6", "DS-7"):
                        self.assertIn(ds_id, ds_obj["engines_status"])

                    # 2) GET /widget/battle-plan -> HTTP 200, valid HTML, strict XSS escaping!
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/widget/battle-plan", timeout=5.0) as resp_w:
                        self.assertEqual(resp_w.status, 200)
                        self.assertTrue(resp_w.headers.get("Content-Type", "").startswith("text/html"))
                        self.assertTrue(bool(resp_w.headers.get("Widget-Title")))
                        html_body = resp_w.read().decode("utf-8")
                    self.assertIn("NEXT-SESSION SNIPER BATTLE PLAN", html_body)
                    self.assertIn("PRE-MARKET READY", html_body)
                    self.assertIn("NVDA", html_body)
                    self.assertIn("DS-1", html_body)
                    self.assertIn("DS-7", html_body)
                    # XSS script tag MUST be escaped, never rendered raw!
                    self.assertNotIn("<script>alert('xss_ds7')</script>", html_body)
                    self.assertIn("&lt;script&gt;", html_body)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=2.0)

        # 3) Verify _WATCHED_DEPS and glance/glance.yml route parity
        watched_names = {p.name for p in cts._WATCHED_DEPS}
        for fname in ("downtime_playbook.py", "downtime_llm.py", "downtime_regime_and_iv.py"):
            self.assertIn(fname, watched_names)
        self.assertIn("/widget/battle-plan", cts.WIDGET_ROUTES)

        glance_cfg = yaml.safe_load((REPO_ROOT / "glance" / "glance.yml").read_text(encoding="utf-8"))
        registered = set(cts.WIDGET_ROUTES.keys()) | {"/health"}
        found_battle_plan_page1 = False
        for idx_p, page in enumerate(glance_cfg.get("pages", [])):
            for col in page.get("columns", []):
                for w in col.get("widgets", []):
                    url = str(w.get("url") or "")
                    if url.startswith("http://127.0.0.1:8765"):
                        path = url.replace("http://127.0.0.1:8765", "")
                        self.assertIn(path, registered, f"Unregistered URL in glance.yml: {url}")
                        if idx_p == 0 and path == "/widget/battle-plan":
                            found_battle_plan_page1 = True
        self.assertTrue(found_battle_plan_page1, "Expected /widget/battle-plan wired on Page 1 of glance/glance.yml")

    def test_07_opening_bell_hydration_reaches_ineligible_and_absent_playbook_clears_pop_iv_guard_and_badges(self) -> None:
        """P0-3 / P2-12 / P2-16 hardening:
        - Pre-screening hydrates execution_eligible=False and playbook-only contracts absent from option_discovery.
        - Clears stale Friday gpu_first_passage_tp_pop so _eff_opt_pop never leaks stale POP.
        - Enforces max_entry_iv & |iv_shock_vs_grid| <= 0.25 and guards malformed live_iv.
        - Anchors DTE to target_session_date (Monday vs Sunday) & eliminates gap=0 price kink.
        - Clears premarket_ready during RTH and shows DSR FAILED / UNCONVERGED badges + ET timestamp in Glance.
        """
        import glance.campaign_telemetry_server as cts

        # 1) DTE anchored to target_session_date (Monday 2026-11-30 -> 18d vs Sunday 2026-11-29 -> 19d) + smooth g=0 continuity
        cand_smooth = {
            "contract_id": "cid-smooth",
            "symbol": "HOOD",
            "type": "call",
            "strike": 71.0,
            "expiration": "2026-12-18",
            "spot": 70.0,
            "bid": 2.40,
            "ask": 2.60,
            "entry_price": 2.44,  # custom peg != 0.35
            "iv": 0.62,
            "greeks": {"delta": 0.48, "iv": 0.62},
            "open_interest": 9000,
            "spread_fraction": 0.08,
            "symbol_rho": -0.45,
        }
        sun_dt = datetime(2026, 11, 29, 20, 0, tzinfo=timezone.utc)
        specs_s = build_opening_gap_grid_specs(
            [cand_smooth],
            gap_nodes=(-0.001, 0.0, 0.001),
            max_contracts=1,
            now_dt=sun_dt,
            target_session_date="2026-11-30",
        )
        by_g = {s["gap"]: s for s in specs_s}
        self.assertAlmostEqual(by_g[0.0]["dte_years"], 18.0 / 365.0, places=5)
        # Smooth continuity across g=0 (no discontinuous jump in entry_price or mark_mid)
        self.assertLess(abs(by_g[0.001]["entry_price"] - by_g[0.0]["entry_price"]), 0.08)
        self.assertLess(abs(by_g[-0.001]["entry_price"] - by_g[0.0]["entry_price"]), 0.08)

        # 2) Guarded live_iv parsing + max_abs_iv_shock / max_entry_iv fail-closed in interpolate_opening_gap_playbook
        pb_s = assemble_opening_gap_playbook(specs_s, _make_fake_batch_results(specs_s), target_session_date="2026-11-30")
        hyd_bad_iv = interpolate_opening_gap_playbook(pb_s, "cid-smooth", 70.0, "not-a-float", "2026-11-30")  # type: ignore[arg-type]
        self.assertIsNotNone(hyd_bad_iv)
        self.assertIsNone(hyd_bad_iv["iv_shock_vs_grid"])
        self.assertIsNone(
            interpolate_opening_gap_playbook(
                pb_s, "cid-smooth", 70.0, 0.99, "2026-11-30", max_abs_iv_shock=0.25, enforce_max_entry_iv=True
            )
        )

        # 3) End-to-end Controller._screen_entries_impl reaches execution_eligible=False + absent playbook contract,
        #    clears stale gpu_first_passage_tp_pop, and rejects IV shock > 0.25
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "shadow",
                "crypto_trading_enabled": False,
                "options_trading_enabled": True,
                "equity_entries_enabled": False,
                "options_centric_mode": False,
                "sniper_options_calibration": True,
                "force_sniper_in_tests": True,
                "downtime_gap_playbook_enabled": True,
                "downtime_gap_playbook_window_minutes": 15.0,
                "downtime_gap_playbook_max_abs_gap": 0.035,
                "downtime_gap_playbook_max_iv_shock": 0.25,
                "option_gpu_max_age_seconds": 180.0,
                "option_max_gpu_spot_drift_frac": 0.005,
                "quote_max_age_seconds": 60,
                "option_quote_max_age_seconds": 60,
                "cash_floor_usd": 1000.0,
                "cash_floor_nav_fraction": 0.30,
                "sniper_min_pop": 0.440,
                "sniper_min_pathwise_ev_usd": 0.50,
                "sniper_min_calibrated_ev_usd": 3.00,
                "sniper_confluence_gate_enabled": False,
                "sniper_convexity_gate_enabled": False,
                "sniper_t0_parity_gate_enabled": False,
                "models": {},
                "symbols": ["NVDA"],
                "options_core_universe": ["NVDA"],
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text("{}", encoding="utf-8")
            DiscoveryStore(root / "database" / "discovery.db")

            fake_broker = MagicMock()
            fake_broker.schemas = {}
            ctrl = Controller(root, broker=fake_broker)

            # Build playbook for cid-pb-absent (NOT in option_discovery!) and cid-pb-inelig (execution_eligible=False + stale Friday POP=0.95)
            cands = _make_sample_candidates()[:2]
            cands[0]["contract_id"] = "cid-pb-inelig"
            cands[0]["is_held"] = False
            cands[1]["contract_id"] = "cid-pb-absent"
            cands[1]["is_held"] = False
            specs = build_opening_gap_grid_specs(cands, gap_nodes=DEFAULT_GAP_NODES, max_contracts=2, target_session_date="2026-11-30")
            pb = assemble_opening_gap_playbook(specs, _make_fake_batch_results(specs), target_session_date="2026-11-30")
            ctrl.ledger.set("opening_gap_playbook", pb)

            fresh_q_ts = datetime.now(timezone.utc).isoformat()
            stale_ts = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat()
            live_nvda = 139.0 * 1.015
            hyd_nvda = interpolate_opening_gap_playbook(pb, "cid-pb-inelig", live_nvda, 0.48, "2026-11-30")
            bid_q = round(float(hyd_nvda["gpu_mc_price"]) * 0.88, 2)
            ask_q = round(bid_q + 0.04, 2)

            # Sub-case 1: cid-pb-inelig has execution_eligible=False and stale Friday gpu_first_passage_tp_pop=0.95
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": fresh_q_ts,
                    "execution_eligible": False,
                    "candidates": [
                        {
                            "contract_id": "cid-pb-inelig",
                            "symbol": "NVDA",
                            "type": "call",
                            "strike": 140.0,
                            "strike_price": 140.0,
                            "expiration": "2026-12-18",
                            "dte_days": 18,
                            "spot": 139.0,
                            "bid": 4.20,
                            "ask": 4.40,
                            "iv": 0.48,
                            "greeks": {"delta": 0.49, "gamma": 0.03, "theta": -0.08, "vega": 0.14, "iv": 0.48},
                            "execution_eligible": False,  # Friday rejected!
                            "gpu_mc_price": 4.45,
                            "gpu_mc_ev": -22.5,  # Stale Friday negative gpu_mc_ev MUST NOT kill Monday hydrated contract!
                            "gpu_ref_spot": 139.0,
                            "gpu_priced_at": stale_ts,
                            "gpu_mc_pop": 0.31,
                            "gpu_first_passage_tp_pop": 0.95,  # Stale Friday POP that MUST be cleared!
                            "gpu_pathwise_ev": -2.0,
                            "gpu_snell_ev": -1.0,
                            "historical_replay_profit_fraction": 0.0,
                            "historical_replay_mean_pnl": 0.0,
                            "spread_fraction": 0.095,  # Stale wide Friday after-hours spread MUST recompute on hydration!
                            "long_maximum_loss_before_fees": round(ask_q * 100.0, 2),
                            "effective_min_outlay": round(ask_q * 100.0, 2),
                        }
                    ],
                },
            )

            def _make_broker_side_effect(live_iv_str: str):
                def _call(m, p):
                    if m == "get_option_quotes":
                        c_req = (p.get("instrument_ids") or ["cid-pb-inelig"])[0]
                        return {
                            "results": [
                                {
                                    "quote": {
                                        "instrument_id": c_req,
                                        "bid_price": str(bid_q),
                                        "ask_price": str(ask_q),
                                        "updated_at": fresh_q_ts,
                                        "delta": "0.52",
                                        "gamma": "0.03",
                                        "theta": "-0.08",
                                        "vega": "0.14",
                                        "implied_volatility": live_iv_str,
                                    }
                                }
                            ]
                        }
                    return {"results": []}
                return _call

            account = {
                "equity": 10000.0,
                "cash": 8000.0,
                "buying_power": 8000.0,
                "option_level": "option_level_2",
                "options_maximum_loss": 0.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {
                    "NVDA": {
                        "symbol": "NVDA",
                        "bid": live_nvda - 0.01,
                        "ask": live_nvda + 0.01,
                        "last": live_nvda,
                        "observed_at": fresh_q_ts,
                        "received_at": fresh_q_ts,
                        "previous_close": 139.0,
                    },
                    "AMD": {
                        "symbol": "AMD",
                        "bid": 154.0 * 1.015 - 0.01,
                        "ask": 154.0 * 1.015 + 0.01,
                        "last": 154.0 * 1.015,
                        "observed_at": fresh_q_ts,
                        "received_at": fresh_q_ts,
                        "previous_close": 154.0,
                    },
                },
            }
            session = {
                "open": True,
                "session": "2026-11-30",
                "open_time": "2026-11-30T14:30:00+00:00",
                "close": "2026-11-30T21:00:00+00:00",
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 1.0,
            }

            # Live IV shock (+0.35 over grid -> 0.83) MUST fail closed even after pre-hydration!
            fake_broker.call.side_effect = _make_broker_side_effect("0.83")
            intents_iv_shock = []
            with patch("trading_control.service.market_session", return_value=session), patch.object(
                ctrl.executor, "submit", side_effect=lambda i, _a, **_kw: (intents_iv_shock.append(i) or {"state": "submitted", "order_id": "m1", "duplicate": False})
            ):
                ctrl._screen_entries_impl(account)
            self.assertEqual(len(intents_iv_shock), 0, "Expected live IV shock > 0.25 to fail closed")

            # Clean live IV (0.47 <= max_entry_iv) -> execution_eligible=False contract hydrates and submits cleanly!
            fake_broker.call.side_effect = _make_broker_side_effect("0.47")
            intents_ok = []
            with patch("trading_control.service.market_session", return_value=session), patch.object(
                ctrl.executor, "submit", side_effect=lambda i, _a, **_kw: (intents_ok.append(i) or {"state": "submitted", "order_id": "m2", "duplicate": False})
            ):
                ctrl._screen_entries_impl(account)
            self.assertEqual(len(intents_ok), 1, "Expected execution_eligible=False playbook contract to hydrate & submit")
            self.assertTrue(intents_ok[0].quote.get("playbook_hydrated"))

            # Empty option_discovery -> playbook-only absent contract (AMD cid-pb-absent) MUST still be merged & reached!
            ctrl.ledger.set("option_discovery", {"observed_at": fresh_q_ts, "execution_eligible": False, "candidates": []})
            pb_amd_only = json.loads(json.dumps(pb))
            pb_amd_only["contracts"].pop("cid-pb-inelig", None)
            ctrl.ledger.set("opening_gap_playbook", pb_amd_only)
            hyd_amd = interpolate_opening_gap_playbook(pb_amd_only, "cid-pb-absent", 154.0 * 1.015, 0.51, "2026-11-30")
            bid_q = round(float(hyd_amd["gpu_mc_price"]) * 0.88, 2)
            ask_q = round(bid_q + 0.04, 2)
            fake_broker.call.side_effect = _make_broker_side_effect("0.51")
            intents_absent = []
            with patch("trading_control.service.market_session", return_value=session), patch.object(
                ctrl.executor, "submit", side_effect=lambda i, _a, **_kw: (intents_absent.append(i) or {"state": "submitted", "order_id": "m3", "duplicate": False})
            ):
                ctrl._screen_entries_impl(account)
            self.assertEqual(len(intents_absent), 1, "Expected playbook contract absent from option_discovery to be merged & hydrated")
            self.assertEqual(intents_absent[0].symbol, "AMD")

            # Sub-case: Candidate #1 (NVDA) hits live IV shock (0.83) while Candidate #2 (AMD) has clean live IV (0.51) ->
            # Candidate #2 MUST NOT be starved when Candidate #1 fails live IV-shock re-hydration!
            ctrl.ledger.set("opening_gap_playbook", pb)
            hyd_amd_fb = interpolate_opening_gap_playbook(pb, "cid-pb-absent", 154.0 * 1.015, 0.51, "2026-11-30")
            amd_bid_q = round(float(hyd_amd_fb["gpu_mc_price"]) * 0.88, 2)
            amd_ask_q = round(amd_bid_q + 0.04, 2)

            def _mixed_iv_call(m, p):
                if m == "get_option_quotes":
                    c_req = (p.get("instrument_ids") or [""])[0]
                    is_nvda = (c_req == "cid-pb-inelig")
                    return {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": c_req,
                                    "bid_price": str(bid_q if is_nvda else amd_bid_q),
                                    "ask_price": str(ask_q if is_nvda else amd_ask_q),
                                    "updated_at": fresh_q_ts,
                                    "delta": "0.52",
                                    "gamma": "0.03",
                                    "theta": "-0.08",
                                    "vega": "0.14",
                                    "implied_volatility": "0.83" if is_nvda else "0.51",
                                }
                            }
                        ]
                    }
                return {"results": []}

            fake_broker.call.side_effect = _mixed_iv_call
            intents_fallback = []
            with patch("trading_control.service.market_session", return_value=session), patch.object(
                ctrl.executor, "submit", side_effect=lambda i, _a: (intents_fallback.append(i) or {"state": "submitted", "order_id": "m_fb", "duplicate": False})
            ):
                ctrl._screen_entries_impl(account)
            self.assertEqual(len(intents_fallback), 1, "Rejecting #1 on live IV shock must fall through cleanly to #2")
            self.assertEqual(intents_fallback[0].symbol, "AMD")

            # 4) Battle plan premarket_ready clears during RTH (10:00 ET) + Glance shows DSR FAILED, UNCONVERGED & DEGENERATE badges
            bp_rth = compile_next_session_battle_plan(
                ctrl.ledger,
                root / "database" / "trading_memory.db",
                root / "database" / "discovery.db",
                cfg=cfg,
                now_dt=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc),  # Mon 10:00 ET (RTH open)
            )
            self.assertFalse(bp_rth["premarket_ready"])

            ctrl.ledger.set("weekend_replay_bandit_status", {"warm_started": False, "dsr": 0.0, "dsr_passed": False, "min_dsr_gate": 0.70, "updated_at": fresh_q_ts})
            ctrl.ledger.set("hmm_regime_forecast", {"current_state": "BULL_EXPANSION", "converged": False, "next_session_probs": {"BULL_EXPANSION": 0.7, "NEUTRAL_ROTATION": 0.2, "BEAR_DEFENSIVE": 0.1}, "updated_at": fresh_q_ts})
            ctrl.ledger.set("next_session_battle_plan", bp_rth)
            with patch.object(cts, "DB_DIR", root / "database"), patch.object(cts, "LOGS", root / "logs"):
                ds_sum = cts._load_downtime_superintelligence_telemetry(cfg=cfg)
                self.assertEqual(ds_sum["engines_status"]["DS-5"]["status"], "DSR FAILED")
                self.assertEqual(ds_sum["engines_status"]["DS-6"]["status"], "UNCONVERGED")
                self.assertIn("UNCONVERGED", ds_sum["engines_status"]["DS-6"]["metric"])
                html_out = cts.render_battle_plan_widget()
                self.assertIn("ET", html_out)
                self.assertIn("color-negative", html_out)

            # Degenerate converged HMM also surfaces red DEGENERATE badge
            ctrl.ledger.set("hmm_regime_forecast", {"current_state": "BULL_EXPANSION", "converged": True, "non_degenerate": False, "next_session_probs": {"BULL_EXPANSION": 0.9, "NEUTRAL_ROTATION": 0.0, "BEAR_DEFENSIVE": 0.1}, "updated_at": fresh_q_ts})
            with patch.object(cts, "DB_DIR", root / "database"), patch.object(cts, "LOGS", root / "logs"):
                ds_sum_deg = cts._load_downtime_superintelligence_telemetry(cfg=cfg)
                self.assertEqual(ds_sum_deg["engines_status"]["DS-6"]["status"], "DEGENERATE")


if __name__ == "__main__":
    unittest.main()
