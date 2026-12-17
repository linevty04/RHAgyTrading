"""
Comprehensive hermetic regression suite for all Thursday, November 12, 2026
Deep-Dive Audit Remediations (Slices A, B, C, and D):

1. Option exit ratchet (`PFE` scenario: no empty `(P_0, min(eff_stop, M_cap - s/2)]` trap,
   live-runtime `bid <= P_0` exit when `peak` armed `eff_stop`, `eff_stop` wired into `is_stop`)
   and `$0.05`-tick `$0.20/$0.30` (`40%` spread) protective stop tolerance (`ACB` scenario).
2. Partial-fill + cancel option reconciliation (`ACB` `6af6194c` scenario: `processed_quantity=1`
   on `'cancelled'` order preserves `$25.00` proceeds, `-$15.00` realized loss, lot settlement,
   anchor closure, and true `exit_reason` without `'long_call'`/`'long_put'` overwrite).
3. `fair_equity_price` NBBO `[bid, ask]` clamp + `seed_protection` ignoring off-book Form-T `last`
   spikes (`LUNR` scenario: `bid=13.04, ask=13.12, last=13.4127` does NOT ratchet stop to `13.20`).
4. `accounting.py:risk_marks` closed-OPRA (`16:00-09:30 ET`) option drop guard (`-3.078%` pre-market
   does not trigger cycle-1 `-3.0%` halt, while real regular-hours `-3.27%` drop still halts).
5. `compute_bayesian_kelly_posterior` & `_load_qtpo_and_prior_outcomes` calibration fixes:
   no negative-momentum `"Institutional Pullback"` boost, positive `ou_undervalued_z` (overbought)
   gets no mean-reversion boost, and no free `+0.055` core ticker gift / double-counted priors.
6. `options_worker`, `gpu_options_pricer`, & `options_campaign_bridge`: `steps >= 64` Bates barrier
   with stochastic-vol vega sensitivity & pure physical POP; no optimistic pre-GPU `True` defaults;
   `America/New_York` ET midnight pruning & DST-aware `parse_et_time_fraction`; intraday 0-DTE `T << 1/365`.
7. `quant_worker`, `universe_worker`, `equity_sim_tracker`, & `qlab_quantum_portfolio_optimizer`:
   core symbols + `SPY/QQQ` never truncated; LSM `snell_optimal_return` eliminates prophet lookahead
   bias on zero/negative-drift paths; `1hr` burst & `20d/252d` Kelly variance scaling; penny/crash
   ranking filter; `backfill_equity_sim_anchors` deduplication across buy/sell order IDs; un-demeaned
   Sortino downside semivariance.
8. `execution.py` + `_select_hifo_tax_lots` (`id` + `open_lot_id` retained internally, broker payload
   stripped strictly to `{'open_lot_id', 'quantity'}` and omitted in `all_day_hours`); `UnknownSubmission`
   `order_check_id` / fallback matching & option fee capture in `costs`; `news_worker` `published_at`
   passthrough & live `control.db` spot precedence; `research_service` ET date guard & `pilot` dedupe;
   `ShadowBook` default `0.60` vs config `shadow_entry_hurdle`; scheduler `.ps1` log rotation caps.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np

from engine.options_campaign_bridge import parse_et_time_fraction
from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
from Options_Trading_Campaign.feed_sediment_calibrator import FeedSedimentCalibrator
from trading_control.accounting import risk_marks
from trading_control.discovery_store import DiscoveryStore
from trading_control.equity_sim_tracker import (
    backfill_equity_sim_anchors,
    close_equity_anchor,
    ensure_equity_sim_tables,
    record_pretrade_equity_anchor,
)
from trading_control.execution import ExecutionService
from trading_control.ledger import Ledger
from trading_control.news_worker import NewsWorker, parse_json_payload_with_retry
from trading_control.option_sim_tracker import (
    ensure_option_sim_tables,
    normalize_exit_reason,
    record_pretrade_option_anchor,
)
import trading_control.options_worker as options_worker_mod
from trading_control.options_worker import OptionsWorker, compute_intraday_dte_years
from trading_control.quant_worker import QuantWorker, compute_lsm_snell_return
from trading_control.research_service import ResearchService
from trading_control.service import Controller, fair_equity_price
from trading_control.shadow import ShadowBook
from trading_control.types import OrderIntent, RiskDecision
from trading_control.universe_worker import UniverseWorker, score_universe_candidate


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_hermetic_controller(tmpdir: str, extra_cfg: dict | None = None) -> Controller:
    root = Path(tmpdir)
    (root / "database" / "research").mkdir(parents=True, exist_ok=True)
    (root / "database" / "observed").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)

    cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    cfg["mode"] = "live"
    cfg["concentrated_live_mode"] = True
    if extra_cfg:
        cfg.update(extra_cfg)
    (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    disc_cfg_src = REPO_ROOT / "trading_control" / "discovery_config.json"
    if disc_cfg_src.exists():
        (root / "trading_control" / "discovery_config.json").write_text(
            disc_cfg_src.read_text(encoding="utf-8-sig"),
            encoding="utf-8",
        )

    model_rel = cfg["models"]["momentum_baseline"]["model_path"]
    model_path = root / model_rel
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_doc = {
        "version": "nov12_test_v1",
        "weights": [0.40, 0.30, -0.05],
        "mean": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "intercept": 0.0,
    }
    model_path.write_text(json.dumps(model_doc), encoding="utf-8")

    ctrl = Controller(root)
    ctrl.ledger.register_model("nov12_test_v1", "production", {"walk_forward_mean": 0.025})
    return ctrl


def _init_memory_db(mem_db: Path) -> None:
    mem_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(mem_db))) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trades (
                order_id TEXT PRIMARY KEY,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                order_type TEXT,
                status TEXT,
                catalyst_rationale TEXT,
                created_at TEXT,
                average_cost REAL,
                realized_pnl REAL
            );
            CREATE TABLE IF NOT EXISTS options_trades (
                order_id TEXT PRIMARY KEY,
                ref_id TEXT,
                symbol TEXT,
                strategy TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                side TEXT,
                position_effect TEXT,
                quantity INTEGER,
                limit_price REAL,
                fill_price REAL,
                direction TEXT,
                premium_total REAL,
                collateral_locked REAL,
                pop REAL,
                delta REAL,
                iv REAL,
                status TEXT,
                created_at TEXT,
                closed_at TEXT,
                realized_pnl REAL
            );
            CREATE TABLE IF NOT EXISTS options_positions (
                instrument_id TEXT PRIMARY KEY,
                symbol TEXT,
                strategy TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                side TEXT,
                quantity INTEGER,
                average_open_price REAL,
                current_mark REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                collateral_locked REAL,
                high_watermark REAL,
                stop_loss REAL,
                take_profit REAL,
                created_at TEXT,
                updated_at TEXT,
                delta REAL
            );
            CREATE TABLE IF NOT EXISTS live_positions (
                symbol TEXT PRIMARY KEY,
                shares REAL,
                avg_cost REAL,
                current_price REAL,
                current_value REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                total_value REAL,
                equity_value REAL,
                options_value REAL,
                cash REAL,
                buying_power REAL,
                unsettled_funds REAL
            );
            """
        )
        ensure_option_sim_tables(conn)
        ensure_equity_sim_tables(conn)


class Nov12DeepDiveRemediationsTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Option Exit Ratchet (`PFE`) + $0.05-Tick Protective Stop (`ACB`)
    # ------------------------------------------------------------------
    def test_01a_option_exit_ratchet_pfe_no_empty_interval_trap_and_live_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            ctrl.executor.submit = MagicMock(return_value={"state": "submitted", "order_id": "mock_opt_oid"})
            now_utc = datetime.now(timezone.utc)
            cid = "opt_pfe_29c"
            # PFE 12/11 $29C: entry $1.02, peak $1.27 (+24.51% -> eff_stop ~= $1.12)
            ctrl.ledger.set("option_peaks", {cid: 1.27})
            account = {
                "option_positions": {
                    cid: {
                        "symbol": "PFE",
                        "side": "long",
                        "option_type": "call",
                        "average_premium": 1.02,
                        "quantity": 1,
                        "expiration_date": (now_utc.date() + timedelta(days=29)).isoformat(),
                        "multiplier": 100.0,
                    }
                },
                "orders": [],
            }
            rth_session = {
                "session": now_utc.date().isoformat(),
                "open_time": (now_utc - timedelta(hours=2)).isoformat(),
                "market_hours": "regular_hours",
                "is_extended": False,
                "close": (now_utc + timedelta(hours=3)).isoformat(),
            }

            # Subcase A: bid=1.10 <= eff_stop ($1.12) while ask=1.32 puts mid=1.21 above old mid_mark ceiling (~1.194)
            ctrl.broker.call = MagicMock(
                return_value={
                    "results": [
                        {
                            "quote": {
                                "instrument_id": cid,
                                "bid_price": "1.10",
                                "ask_price": "1.32",
                                "updated_at": now_utc.isoformat(),
                                "delta": "0.45",
                            }
                        }
                    ]
                }
            )
            props_mid_high = ctrl.monitor_options(account, rth_session)
            self.assertEqual(len(props_mid_high), 1, "Ratchet exit must not collapse when mid exceeds eff_stop cap")
            self.assertEqual(props_mid_high[0]["contract"], cid)

            # Subcase B: In live runtime, if bid slips to/below entry ($1.00 <= $1.02) after $1.27 peak,
            # eff_stop (~$1.12) must still trigger exit instead of bleeding down to $0.69 (-32%)!
            ctrl.ledger.set("option_peaks", {cid: 1.27})
            ctrl.broker.call = MagicMock(
                return_value={
                    "results": [
                        {
                            "quote": {
                                "instrument_id": cid,
                                "bid_price": "1.00",
                                "ask_price": "1.06",
                                "updated_at": now_utc.isoformat(),
                                "delta": "0.40",
                            }
                        }
                    ]
                }
            )
            with patch.object(ctrl, "_is_live_runtime", return_value=True):
                props_live_slip = ctrl.monitor_options(account, rth_session)
            self.assertEqual(len(props_live_slip), 1, "Live runtime must exit when bid <= eff_stop even if bid <= entry")
            self.assertEqual(props_live_slip[0]["contract"], cid)

            # Subcase C: Non-live adversarial check: when peak has NOT armed a ratchet above entry
            # (peak=1.02 -> eff_stop=0.714) and mark=0.98 is below entry but well above eff_stop, 0 proposals fire
            ctrl.ledger.set("option_peaks", {cid: 1.02})
            ctrl.broker.call = MagicMock(
                return_value={
                    "results": [
                        {
                            "quote": {
                                "instrument_id": cid,
                                "bid_price": "0.96",
                                "ask_price": "1.00",
                                "updated_at": now_utc.isoformat(),
                                "delta": "0.42",
                            }
                        }
                    ]
                }
            )
            with patch.object(ctrl, "_is_live_runtime", return_value=False):
                props_no_stop = ctrl.monitor_options(account, rth_session)
            self.assertEqual(len(props_no_stop), 0)

    def test_01b_option_stop_not_frozen_on_5c_tick_acb_40pct_spread(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            ctrl.executor.submit = MagicMock(return_value={"state": "submitted", "order_id": "mock_acb_oid"})
            now_utc = datetime.now(timezone.utc)
            cid = "8a8b1470-d7a5-4012-b6a7-f3d8eca0ea91"
            # ACB 12/18 $5C: entry $0.40, 2-tick quote $0.20/$0.30 ($0.10 spread = 40% of $0.25 mid)
            account = {
                "option_positions": {
                    cid: {
                        "symbol": "ACB",
                        "side": "long",
                        "option_type": "call",
                        "average_premium": 0.40,
                        "quantity": 2,
                        "expiration_date": (now_utc.date() + timedelta(days=36)).isoformat(),
                        "multiplier": 100.0,
                    }
                },
                "orders": [],
            }
            rth_session = {
                "session": now_utc.date().isoformat(),
                "open_time": (now_utc - timedelta(hours=3)).isoformat(),
                "market_hours": "regular_hours",
                "is_extended": False,
                "close": (now_utc + timedelta(hours=2)).isoformat(),
            }
            ctrl.broker.call = MagicMock(
                return_value={
                    "results": [
                        {
                            "quote": {
                                "instrument_id": cid,
                                "bid_price": "0.20",
                                "ask_price": "0.30",
                                "updated_at": now_utc.isoformat(),
                                "delta": "0.28",
                            }
                        }
                    ]
                }
            )
            props = ctrl.monitor_options(account, rth_session)
            self.assertEqual(len(props), 1, "2-tick $0.10 spread ($0.20/$0.30) must not freeze protective option stop")
            self.assertEqual(props[0]["contract"], cid)
            submitted_intent = ctrl.executor.submit.call_args.args[0]
            self.assertEqual(submitted_intent.side, "sell")
            self.assertAlmostEqual(float(submitted_intent.limit_price), 0.20, places=4)

    # ------------------------------------------------------------------
    # 2. Partial-Fill + Cancel Option Reconciliation (`ACB` `6af6194c`)
    # ------------------------------------------------------------------
    def test_02_partial_fill_cancelled_option_reconcile_preserves_proceeds_loss_anchor_and_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            mem_db = Path(tmp) / "database" / "trading_memory.db"
            _init_memory_db(mem_db)

            cid = "8a8b1470-d7a5-4012-b6a7-f3d8eca0ea91"
            open_oid = "6aeb54b4-b42d-4c8a-a723-32c6ac1f3a6d"
            part_oid = "6af6194c-cbf1-479d-86cf-859dabdea196"
            rem_oid = "6af61a0e-9163-425d-9a1c-4b53e5eff286"

            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO options_trades (
                        order_id, ref_id, symbol, strategy, option_type, strike, expiration_date,
                        side, position_effect, quantity, limit_price, fill_price, direction,
                        premium_total, collateral_locked, pop, delta, iv, status, created_at, closed_at, realized_pnl
                    ) VALUES (?, ?, 'ACB', 'options_momentum_breakout', 'call', 5.0, '2026-12-18',
                              'buy', 'open', 2, 0.40, 0.40, 'debit', -80.0, 80.0, 0.58, 0.45, 0.65,
                              'filled', '2026-11-06T15:10:00Z', NULL, 0.0)
                    """,
                    (open_oid, "ref_open_acb"),
                )

            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="ACB",
                option_type="call",
                strike=5.0,
                expiration_date="2026-12-18",
                quantity=2,
                limit_price=0.40,
                candidate={"spot": 5.10, "bid": 0.38, "ask": 0.40, "iv": 0.65, "greeks": {"delta": 0.45}},
                quote={"bid": 0.38, "ask": 0.40},
                order_id=open_oid,
                ref_id="ref_open_acb",
                entry_ts="2026-11-06T15:10:00Z",
            )

            option_orders = [
                {
                    "id": part_oid,
                    "chain_symbol": "ACB",
                    "state": "cancelled",
                    "type": "limit",
                    "direction": "credit",
                    "quantity": "2.00000",
                    "processed_quantity": "1.00000",
                    "pending_quantity": "0.00000",
                    "canceled_quantity": "1.00000",
                    "price": "0.25000000",
                    "premium": "25.00000000",
                    "processed_premium": "25",
                    "trade_value_multiplier": "100.0000",
                    "closing_strategy": "long_call",
                    "created_at": "2026-11-12T19:53:48.204642Z",
                    "updated_at": "2026-11-12T19:57:00.643579Z",
                    "legs": [
                        {
                            "option_id": cid,
                            "side": "sell",
                            "position_effect": "close",
                            "expiration_date": "2026-12-18",
                            "strike_price": "5.0000",
                            "option_type": "call",
                            "executions": [
                                {
                                    "id": "3243f314-08a7-4018-ae97-afd701eb5e58",
                                    "price": "0.25000000",
                                    "quantity": "1.00000",
                                    "timestamp": "2026-11-12T19:53:48.390000Z",
                                }
                            ],
                        }
                    ],
                },
                {
                    "id": rem_oid,
                    "chain_symbol": "ACB",
                    "state": "filled",
                    "type": "limit",
                    "direction": "credit",
                    "quantity": "1.00000",
                    "processed_quantity": "1.00000",
                    "pending_quantity": "0.00000",
                    "canceled_quantity": "0.00000",
                    "price": "0.20000000",
                    "premium": "20.00000000",
                    "processed_premium": "20",
                    "trade_value_multiplier": "100.0000",
                    "closing_strategy": "long_call",
                    "created_at": "2026-11-12T19:57:01.300920Z",
                    "updated_at": "2026-11-12T19:57:02.100000Z",
                    "legs": [
                        {
                            "option_id": cid,
                            "side": "sell",
                            "position_effect": "close",
                            "expiration_date": "2026-12-18",
                            "strike_price": "5.0000",
                            "option_type": "call",
                            "executions": [
                                {
                                    "id": "exec_acb_lot2",
                                    "price": "0.20000000",
                                    "quantity": "1.00000",
                                    "timestamp": "2026-11-12T19:57:02.000000Z",
                                }
                            ],
                        }
                    ],
                },
            ]

            ctrl.reconcile_legacy_records(
                equity_orders=[],
                option_orders=option_orders,
                positions={},
                quotes={},
                option_positions={},
            )

            with closing(sqlite3.connect(str(mem_db))) as conn:
                part_row = conn.execute(
                    "SELECT quantity, fill_price, premium_total, realized_pnl, closed_at FROM options_trades WHERE order_id=?",
                    (part_oid,),
                ).fetchone()
                rem_row = conn.execute(
                    "SELECT quantity, fill_price, premium_total, realized_pnl, closed_at FROM options_trades WHERE order_id=?",
                    (rem_oid,),
                ).fetchone()
                open_after = conn.execute(
                    "SELECT closed_at FROM options_trades WHERE order_id=?",
                    (open_oid,),
                ).fetchone()
                anchor_row = conn.execute(
                    "SELECT status, realized_pnl, exit_reason FROM option_sim_anchors WHERE contract_id=?",
                    (cid,),
                ).fetchone()

            self.assertIsNotNone(part_row)
            self.assertEqual(int(part_row[0]), 1)
            self.assertAlmostEqual(float(part_row[1]), 0.25, places=4)
            self.assertAlmostEqual(float(part_row[2]), 25.0, places=2)
            self.assertAlmostEqual(float(part_row[3]), -15.0, places=2)
            self.assertIsNotNone(part_row[4], "Partial-fill + cancel close must record closed_at")

            self.assertAlmostEqual(float(part_row[3]) + float(rem_row[3]), -35.0, places=2)
            self.assertIsNotNone(open_after[0], "2-lot open entry must be marked closed after 1+1 partial closes")

            self.assertIsNotNone(anchor_row)
            self.assertEqual(anchor_row[0], "closed")
            self.assertNotIn(str(anchor_row[2] or "").lower(), {"long_call", "long_put"})

    # ------------------------------------------------------------------
    # 3. `fair_equity_price` NBBO Clamp + `seed_protection` (`LUNR`)
    # ------------------------------------------------------------------
    def test_03_fair_equity_price_nbbo_clamp_and_lunr_seed_protection_offbook_last_guard(self):
        # High Form-T outlier last ($13.4127) above ask ($13.12) must clamp/fall back within [bid, ask]
        q_lunr = {"bid": 13.04, "ask": 13.12, "last": 13.4127}
        px_high = fair_equity_price(q_lunr)
        self.assertGreaterEqual(px_high, 13.04)
        self.assertLessEqual(px_high, 13.12)

        # Low outlier last ($12.10) below bid ($13.04) must also stay within [bid, ask]
        px_low = fair_equity_price({"bid": 13.04, "ask": 13.12, "last": 12.10})
        self.assertGreaterEqual(px_low, 13.04)
        self.assertLessEqual(px_low, 13.12)

        # Valid in-spread last ($13.08) remains respected
        self.assertAlmostEqual(fair_equity_price({"bid": 13.04, "ask": 13.12, "last": 13.08}), 13.08, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            now_iso = datetime.now(timezone.utc).isoformat()
            account = {
                "positions": {
                    "LUNR": {
                        "quantity": 32.0,
                        "sellable_quantity": 32.0,
                        "average_cost": 13.04,
                        "market_value": 32.0 * 13.08,
                    }
                },
                "orders": [],
            }
            ctrl.ledger.set(
                "protection",
                {
                    "LUNR": {
                        "stop": 12.75,
                        "target": 13.62,
                        "high": 13.04,
                        "trail_fraction": 0.022,
                        "entry_price": 13.04,
                        "strategy": "momentum_baseline",
                        "established_at": now_iso,
                    }
                },
            )
            quotes = {
                "LUNR": {
                    "symbol": "LUNR",
                    "bid": 13.04,
                    "ask": 13.12,
                    "last": 13.4127,
                    "observed_at": now_iso,
                }
            }
            account["quotes"] = quotes
            ctrl.seed_protection(account)
            prot = ctrl.ledger.get("protection") or {}
            self.assertLess(
                float(prot["LUNR"]["stop"]),
                13.04,
                "Off-book Form-T last print ($13.4127) must NEVER ratchet stop above live bid ($13.04)",
            )
            exits = ctrl.monitor_protection(account)
            self.assertEqual(len(exits), 0, "LUNR must not phantom-stop out when bid == entry ($13.04)")

    # ------------------------------------------------------------------
    # 4. `accounting.py` Closed-OPRA Pre-Market Drop vs RTH Halt
    # ------------------------------------------------------------------
    def test_04_accounting_closed_opra_premarket_option_drop_no_false_halt_vs_rth_halt(self):
        cfg = {
            "daily_loss_fraction": 0.03,
            "weekly_loss_fraction": 0.06,
            "drawdown_fraction": 0.10,
        }
        with tempfile.TemporaryDirectory() as tmp:
            # Case A: Pre-market 07:30 EST (12:30Z) while OPRA is closed: -3.078% drop from unconfirmed option stub
            ledger_pre = Ledger(Path(tmp) / "pre.db")
            ledger_pre.set(
                "account",
                {
                    "equity": 3520.794,
                    "equity_value": 3078.274,
                    "options_value": 387.00,
                    "cash": 55.52,
                },
            )
            risk_marks(ledger_pre, cfg, 3520.794, "2026-11-12T05:05:00Z")
            # Simulate pre-market option mark drop (-$108.37) pushing headline equity -3.078% to $3,412.42
            ledger_pre.set(
                "account",
                {
                    "equity": 3412.42,
                    "equity_value": 3078.274,
                    "options_value": 278.626,
                    "cash": 55.52,
                },
            )
            risk_marks(ledger_pre, cfg, 3412.42, "2026-11-12T12:30:00Z")
            self.assertIsNone(
                ledger_pre.get("halt"),
                "Cycle-1 closed-OPRA pre-market option stub drop (-3.078%) must not trigger 2-hour pre-market halt",
            )

            # Case B: Regular hours 11:00 EST (16:00Z) genuine -3.27% equity drop after regular-open anchor MUST trigger halt
            ledger_rth = Ledger(Path(tmp) / "rth.db")
            risk_marks(ledger_rth, cfg, 3520.00, "2026-11-12T14:40:00Z")
            risk_marks(ledger_rth, cfg, 3520.00, "2026-11-12T14:45:00Z")
            risk_marks(ledger_rth, cfg, 3405.00, "2026-11-12T16:00:00Z")
            halt_rth = ledger_rth.get("halt")
            self.assertIsNotNone(halt_rth, "Genuine regular-hours -3.27% loss must still halt trading")
            self.assertTrue(any("day_pnl" in r for r in halt_rth.get("reasons", [])))

    # ------------------------------------------------------------------
    # 5. `compute_bayesian_kelly_posterior` & Prior Calibration Fixes
    # ------------------------------------------------------------------
    def test_05_posterior_calibration_no_pullback_boost_ou_sign_and_no_free_core_gift(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            mem_db = Path(tmp) / "database" / "trading_memory.db"
            _init_memory_db(mem_db)

            # (a) Negative momentum must NOT get "Institutional Pullback" boost above flat momentum
            p_neg_mom = ctrl.compute_bayesian_kelly_posterior(
                "RDW",
                0.50,
                [-0.02, -0.10, 0.03],
                core_set={"RDW"},
                qtpo_weights={"RDW": 0.05},
            )
            p_flat_mom = ctrl.compute_bayesian_kelly_posterior(
                "RDW",
                0.50,
                [0.0, 0.0, 0.03],
                core_set={"RDW"},
                qtpo_weights={"RDW": 0.05},
            )
            self.assertLessEqual(
                p_neg_mom,
                p_flat_mom,
                "Negative momentum (-2% 5d, -10% 20d) must not receive an Institutional Pullback boost",
            )

            # (b) Overbought positive ou_undervalued_z (+2.2) must NOT get mean-reversion boost
            p_ou_neutral = ctrl.compute_bayesian_kelly_posterior(
                "AAPL",
                0.52,
                [0.01, 0.02, 0.02],
                physics_map={"AAPL": {"ou_undervalued_z": 0.0}},
            )
            p_ou_overbought = ctrl.compute_bayesian_kelly_posterior(
                "AAPL",
                0.52,
                [0.01, 0.02, 0.02],
                physics_map={"AAPL": {"ou_undervalued_z": 2.2}},
            )
            p_ou_undervalued = ctrl.compute_bayesian_kelly_posterior(
                "AAPL",
                0.52,
                [0.01, 0.02, 0.02],
                physics_map={"AAPL": {"ou_undervalued_z": -2.2}},
            )
            self.assertLessEqual(
                p_ou_overbought,
                p_ou_neutral,
                "Positive ou_z (overbought) must not receive a mean-reversion boost",
            )
            self.assertGreaterEqual(p_ou_undervalued, p_ou_overbought)

            # (c) Empty trade history must NOT hand out a free +0.055 hardcoded gift to core tickers
            _, _, prior_edge = ctrl._load_qtpo_and_prior_outcomes()
            self.assertLess(
                float(prior_edge.get("VZ", 0.0)),
                0.055,
                "Core tickers must not receive an unearned +0.055 prior gift when outcome DB is empty",
            )

    # ------------------------------------------------------------------
    # 6. `options_worker`, `gpu_options_pricer`, & `options_campaign_bridge`
    # ------------------------------------------------------------------
    def test_06_options_pricer_bates_64steps_vega_pure_pop_and_et_time_rollover(self):
        # (a) DST-aware Eastern Time parsing: Nov 12 is EST (UTC-5), July 15 is EDT (UTC-4)
        self.assertAlmostEqual(
            parse_et_time_fraction(datetime(2026, 11, 12, 20, 0, tzinfo=timezone.utc)),
            15.0,
            places=4,
        )
        self.assertAlmostEqual(
            parse_et_time_fraction(datetime(2026, 7, 15, 19, 0, tzinfo=timezone.utc)),
            15.0,
            places=4,
        )

        # (b) GPUOptionsPricer default steps >= 64, finite metrics, and vega term in Bates barrier loop
        pricer_path = REPO_ROOT / "Options_Trading_Campaign" / "gpu_options_pricer.py"
        pricer_src = pricer_path.read_text(encoding="utf-8")
        tree = ast.parse(pricer_src)
        default_steps = None
        bates_method_src = ""
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "price_contracts_batched":
                bates_method_src = ast.get_source_segment(pricer_src, node) or ""
                arg_names = [a.arg for a in node.args.args]
                n_defs = len(node.args.defaults)
                for a_name, d_node in zip(arg_names[-n_defs:], node.args.defaults):
                    if a_name == "steps" and isinstance(d_node, ast.Constant):
                        default_steps = int(d_node.value)
        self.assertIsNotNone(default_steps)
        self.assertGreaterEqual(int(default_steps), 64, "GPUOptionsPricer default steps must be >= 64")
        pricer_lower = pricer_src.lower()
        self.assertTrue(
            ("vega" in bates_method_src.lower()) or ("sigma_path_i" in pricer_lower),
            "Bates first-passage option repricing must account for stochastic-vol path repricing (exact sigma_path_i BSM or vega)",
        )

        gpu_py = Path(r"C:\pinokio\api\stable-diffusion-webui-forge\app\venv\Scripts\python.exe")
        try:
            import torch as _t  # type: ignore

            if not isinstance(getattr(_t, "__version__", None), str):
                raise ModuleNotFoundError("mocked torch")
            import Options_Trading_Campaign.gpu_options_pricer as _gop_mod  # type: ignore

            if not isinstance(getattr(getattr(_gop_mod, "torch", None), "__version__", None), str):
                raise ModuleNotFoundError("mocked torch in gpu_options_pricer")
            GPUOptionsPricer = _gop_mod.GPUOptionsPricer

            pricer = GPUOptionsPricer()
            out = pricer.price_contracts_batched(
                [
                    {
                        "spot": 100.0,
                        "strike": 100.0,
                        "ask": 2.80,
                        "iv": 0.30,
                        "iv_eff": 0.32,
                        "dte_years": 21.0 / 365.0,
                        "option_type": "call",
                        "mu_eff": 0.18,
                        "lambda_eff": 1.5,
                        "mu_j_eff": 0.02,
                        "sigma_j": 0.05,
                    }
                ],
                paths=4096,
            )
        except ModuleNotFoundError:
            self.assertTrue(gpu_py.exists(), "GPU Python venv must exist for GPUOptionsPricer runtime check")
            probe_code = (
                f"import json, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer; "
                "p = GPUOptionsPricer(); "
                "o = p.price_contracts_batched([{'spot':100.0,'strike':100.0,'ask':2.80,'iv':0.30,'iv_eff':0.32,"
                "'dte_years':21.0/365.0,'option_type':'call','mu_eff':0.18,'lambda_eff':1.5,'mu_j_eff':0.02,'sigma_j':0.05}], paths=4096); "
                "print(json.dumps(o))"
            )
            proc = subprocess.run([str(gpu_py), "-c", probe_code], capture_output=True, text=True, timeout=45, check=True)
            out = json.loads(proc.stdout.strip().splitlines()[-1])

        self.assertEqual(len(out), 1)
        self.assertTrue(math.isfinite(float(out[0]["mc_price"])))
        self.assertTrue(math.isfinite(float(out[0]["pathwise_ev_dollars"])))
        self.assertGreaterEqual(float(out[0]["first_passage_tp_pop"]), 0.0)
        self.assertLessEqual(float(out[0]["first_passage_tp_pop"]), 1.0)
        if "phys_pop" in out[0]:
            self.assertAlmostEqual(float(out[0]["mc_pop"]), float(out[0]["phys_pop"]), places=6)

        # (c) OptionsWorker source/behavioral checks: no 0.5*P + 0.5*Q blend, no optimistic pre-GPU True,
        # America/New_York date for midnight pruning, and intraday 0-DTE T << 1/365
        ow_mod_src = inspect.getsource(options_worker_mod)
        ow_src = inspect.getsource(OptionsWorker.cycle)
        self.assertNotIn(
            "0.50 * fp_tp_pop + 0.50 * float(b_res['mc_pop'])",
            ow_src,
            "OptionsWorker must not blend physical first-passage POP with risk-neutral terminal POP",
        )
        self.assertNotIn(
            "True if mc_ev_raw is None",
            ow_src,
            "Un-enriched pre-GPU candidates (mc_ev_raw is None) must not default gpu_ev_ok=True",
        )
        self.assertIn(
            "America/New_York",
            ow_mod_src,
            "OptionsWorker expiration pruning and DTE math must use America/New_York date",
        )
        self.assertNotIn(
            "c_dte=max(1,(datetime.fromisoformat(c_exp).date()-today).days)",
            ow_src,
            "OptionsWorker 0-DTE must use intraday fractional time-to-expiry T << 1/365 rather than clamping c_dte=max(1,...)",
        )
        # At 15:00 EST (20:00Z) on expiration day 2026-11-12, remaining T is 60 mins = 1/(365*24) ~= 0.000114155 << 1/365
        dte_0dte_15h = compute_intraday_dte_years(
            "2026-11-12",
            now_dt=datetime(2026, 11, 12, 20, 0, tzinfo=timezone.utc),
        )
        self.assertGreater(dte_0dte_15h, 0.0)
        self.assertLess(dte_0dte_15h, 0.0005, "0-DTE at 15:00 EST must have remaining T << 1/365 (~0.000114 yrs)")
        self.assertEqual(normalize_exit_reason("long_call", realized_pnl=-35.0, entry_price=0.40, exit_price=0.225), "stop_loss")

    # ------------------------------------------------------------------
    # 7. `quant_worker`, `universe_worker`, `equity_sim_tracker`, `optimizer`
    # ------------------------------------------------------------------
    def test_07a_quant_worker_core_symbols_lsm_snell_no_foresight_and_kelly_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_hermetic_controller(tmp, extra_cfg={"symbols": ["AAPL", "AMZN", "LUNR", "RDW"]})
            root = Path(tmp)
            dstore = DiscoveryStore(root / "database" / "discovery.db")

            # Seed 110 ranked filler symbols + core/benchmark histories with deterministic negative drift
            rng = np.random.default_rng(123)
            filler_syms = [f"ZZZ{i:03d}" for i in range(110)]
            for idx, sym in enumerate(filler_syms):
                dstore.research(
                    "equity_research",
                    sym,
                    {"symbol": sym, "discovery_score": 100.0 - idx * 0.1},
                    updated_at="2026-11-12T20:00:00Z",
                )

            base_day = datetime(2026, 7, 1, tzinfo=timezone.utc)
            bars_batch = []
            for sym in ["SPY", "QQQ", "AAPL", "AMZN", "LUNR", "RDW"] + filler_syms[:15]:
                px = 100.0
                for d in range(80):
                    # Slight negative drift (-0.15% per day) with 1.2% daily vol
                    ret = -0.0015 + float(rng.normal(0.0, 0.012))
                    px = max(5.0, px * math.exp(ret))
                    bars_batch.append(
                        {
                            "symbol": sym,
                            "as_of": (base_day + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z"),
                            "received_at": "2026-11-12T20:00:00Z",
                            "source": "test",
                            "synthetic": False,
                            "open": px,
                            "high": px * 1.005,
                            "low": px * 0.995,
                            "close": px,
                            "volume": 1_000_000.0,
                        }
                    )
            dstore.upsert_bars(bars_batch)

            _init_memory_db(root / "database" / "trading_memory.db")
            qw = QuantWorker(root)
            qw._broker = MagicMock()
            qw._broker.schemas = {}
            qw._broker.call.return_value = {}
            qw.cfg["gpu_bootstrap_paths"] = 2048
            qw.cfg["auto_recalibration_enabled"] = False
            with patch("engine.qlab_quantum_portfolio_optimizer.DB_PATH", str(root / "database" / "trading_memory.db")):
                qw.cycle()
            qres = qw.ledger.get("quant_research") or {}
            sim_by_sym = {s["symbol"]: s for s in (qres.get("simulations") or [])}

            for must_have in ("SPY", "QQQ", "AAPL", "AMZN", "LUNR", "RDW"):
                self.assertIn(must_have, sim_by_sym, f"Core/benchmark symbol {must_have} must never be truncated")

            # On negative-drift paths, LSM Snell optimal stopping must NOT fabricate +15% prophet lookahead returns!
            for sym_chk in ("SPY", "AAPL", "LUNR"):
                snell_ret = float(sim_by_sym[sym_chk]["snell_optimal_return"])
                self.assertLess(
                    snell_ret,
                    0.05,
                    f"LSM Snell return ({snell_ret:.4f}) on negative-drift series must not show prophet lookahead bias",
                )

            qw_src = inspect.getsource(QuantWorker)
            self.assertTrue(
                "252" in qw_src and ("6.5" in qw_src or "sqrt(6.5)" in qw_src),
                "QuantWorker must scale 1hr burst vol by sqrt(6.5) and Kelly variance by 20/252 horizon",
            )
            econo = (qw.ledger.get("econophysics_signals") or {}).get("signals") or {}
            self.assertIn("AAPL", econo)
            self.assertLess(float(econo["AAPL"]["prob_burst_1hr"]), 0.30)

            # Direct zero-drift martingale check on compute_lsm_snell_return (no +3.8% foresight bias)
            martingale_rng = np.random.default_rng(42)
            z_steps = martingale_rng.normal(0.0, 0.02, size=(4096, 4))
            rel_martingale = np.exp(np.cumsum(z_steps - 0.5 * (0.02 ** 2), axis=1))
            self.assertLess(abs(float(compute_lsm_snell_return(rel_martingale, discount=1.0))), 0.015)

    def test_07b_universe_worker_penalizes_crashing_penny_stocks_and_equity_sim_dedupes_sells(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_hermetic_controller(tmp)
            root = Path(tmp)
            dstore = DiscoveryStore(root / "database" / "discovery.db")

            # Seed crashing $0.85 penny stock vs healthy $180 liquid equity
            dstore.add_symbols_batch(
                [
                    {
                        "symbol": "PARA",
                        "source": "scanner",
                        "name": "Penny Crash Corp",
                        "payload": {
                            "scanner": {"% Change": -0.89, "Relative volume": 18.0},
                            "fundamentals": {"market_cap": 15_000_000.0},
                        },
                    },
                    {
                        "symbol": "NVDA",
                        "source": "scanner",
                        "name": "NVIDIA Corp",
                        "payload": {
                            "scanner": {"% Change": 0.045, "Relative volume": 2.4},
                            "fundamentals": {"market_cap": 3_000_000_000_000.0},
                        },
                    },
                ]
            )
            base_day = datetime(2026, 9, 1, tzinfo=timezone.utc)
            bars = []
            for d in range(30):
                bars.append(
                    {
                        "symbol": "PARA",
                        "as_of": (base_day + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z"),
                        "received_at": "2026-11-12T20:00:00Z",
                        "source": "test",
                        "synthetic": False,
                        "open": 0.85,
                        "high": 0.90,
                        "low": 0.80,
                        "close": 0.85,
                        "volume": 50_000.0,
                    }
                )
                bars.append(
                    {
                        "symbol": "NVDA",
                        "as_of": (base_day + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z"),
                        "received_at": "2026-11-12T20:00:00Z",
                        "source": "test",
                        "synthetic": False,
                        "open": 175.0 + d * 0.2,
                        "high": 176.0 + d * 0.2,
                        "low": 174.0 + d * 0.2,
                        "close": 175.5 + d * 0.2,
                        "volume": 25_000_000.0,
                    }
                )
            dstore.upsert_bars(bars)

            uw = UniverseWorker(root)
            uw._broker = MagicMock()
            uw._broker.schemas = {}
            uw.cycle()
            ranked_map = {r["symbol"]: r["discovery_score"] for r in dstore.ranked(20)}
            self.assertGreater(
                ranked_map["NVDA"],
                ranked_map.get("PARA", -1.0),
                "Crashing sub-$3 penny outlier must not outrank liquid large-cap momentum candidate",
            )
            _, para_ok, _ = score_universe_candidate(
                "PARA",
                scan={"Last": 0.27, "% Change": -0.89, "Relative volume": 18.0},
                fundamentals={"market_cap": 15_000_000.0},
            )
            self.assertFalse(para_ok, "Sub-$3 penny stock must be disqualified by score_universe_candidate")
            _, crash_ok, _ = score_universe_candidate(
                "ADIG",
                scan={"Last": 4.20, "% Change": -0.497, "Relative volume": 12.0, "Volume": 1_500_000.0},
                fundamentals={"market_cap": 250_000_000.0},
            )
            self.assertFalse(crash_ok, "Severe -49.7% crash outlier must be disqualified by score_universe_candidate")

            # Equity sim backfill deduplication: live closed anchor keyed by BUY order_id must NOT be duplicated by SELL order_id
            mem_db = root / "database" / "trading_memory.db"
            _init_memory_db(mem_db)
            buy_oid = "6af62691-37ba-4d99-b59b-a808c337a105"
            sell_oid = "6af6290b-97a6-4cc9-99f1-732c79f43daa"
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    "INSERT INTO trades (order_id, symbol, side, quantity, price, status, created_at, average_cost, realized_pnl) "
                    "VALUES (?, 'LUNR', 'buy', 32, 13.04, 'filled', '2026-11-12T20:50:25Z', 13.04, NULL)",
                    (buy_oid,),
                )
                conn.execute(
                    "INSERT INTO trades (order_id, symbol, side, quantity, price, status, created_at, average_cost, realized_pnl) "
                    "VALUES (?, 'LUNR', 'sell', 32, 13.04, 'filled', '2026-11-12T21:00:59Z', 13.04, 0.0)",
                    (sell_oid,),
                )
            record_pretrade_equity_anchor(
                mem_db,
                symbol="LUNR",
                quantity=32.0,
                limit_price=13.04,
                stop_price=12.75,
                target_price=13.62,
                posterior=0.72,
                quote={"bid": 13.03, "ask": 13.04},
                order_id=buy_oid,
            )
            close_equity_anchor(
                mem_db,
                symbol="LUNR",
                exit_price=13.04,
                realized_pnl=0.0,
                exit_reason="reconciled_sell",
                exit_ts="2026-11-12T21:00:59Z",
            )
            backfill_equity_sim_anchors(mem_db)
            with closing(sqlite3.connect(str(mem_db))) as conn:
                lunr_cnt = conn.execute(
                    "SELECT COUNT(*) FROM equity_sim_anchors WHERE symbol='LUNR'"
                ).fetchone()[0]
            self.assertEqual(
                lunr_cnt,
                1,
                "backfill_equity_sim_anchors must not duplicate already-closed live equity round-trips by sell order_id",
            )

    def test_07c_optimizer_sortino_downside_semivariance_is_undemeaned(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("engine.qlab_quantum_portfolio_optimizer.DB_PATH", str(Path(tmp) / "opt_mem.db")):
                opt = QuantumPortfolioOptimizer(device="cpu")
                opt.has_cuda = False
                # Constant -2% daily losses with tiny jitter: np.cov demeaned this to ~0, whereas true E[min(R,0)^2]*252 ~= 0.1008
                rng = np.random.default_rng(7)
                rets = np.full((40, 2), -0.02, dtype=np.float64) + rng.normal(0.0, 1e-5, size=(40, 2))
                opt_src = inspect.getsource(QuantumPortfolioOptimizer.optimize_portfolio_frontier)
                self.assertNotIn(
                    "np.cov(downside_returns",
                    opt_src,
                    "Sortino downside semivariance must compute un-demeaned second moment around 0, not np.cov",
                )
                if hasattr(opt, "compute_downside_semivariance"):
                    dcov = opt.compute_downside_semivariance(rets, target=0.0, annual_factor=252.0)
                    self.assertGreater(float(dcov[0, 0]), 0.08, "Un-demeaned -2% daily loss semivariance must be ~0.1008")
                res = opt.optimize_portfolio_frontier(
                    symbols=["TEST_A", "TEST_B"],
                    returns_history=rets,
                    expected_returns=np.array([0.145, 0.125]),
                    current_weights=np.array([0.5, 0.5]),
                    num_simulations=4096,
                    risk_free_rate=0.045,
                )
                self.assertEqual(res.get("status"), "success")
                # Excess return is 0.10; un-demeaned downside std is sqrt(0.1008)=0.3175 -> Sortino ~0.315 (vs ~1.29 if demeaned)
                self.assertLess(float(res["max_sortino_ratio"]), 0.50)

    # ------------------------------------------------------------------
    # 8. Tax Lots, UnknownSubmission, News Spot/PublishedAt, Research, Shadow & PS1
    # ------------------------------------------------------------------
    def test_08a_hifo_tax_lots_open_lot_id_schema_and_all_day_hours_omission(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            ctrl.broker.schemas["get_equity_tax_lots"] = True
            ctrl.broker.call = MagicMock(
                return_value={
                    "results": [
                        {"open_lot_id": "lot_low", "quantity": "5", "cost_per_share": "45.10", "term": "short_term"},
                        {"open_lot_id": "lot_high", "quantity": "5", "cost_per_share": "48.20", "term": "short_term"},
                    ]
                }
            )
            lots = ctrl._select_hifo_tax_lots("VZ", 5, current_bid=46.50)
            self.assertEqual(len(lots), 1)
            self.assertEqual(lots[0]["id"], "lot_high")
            self.assertEqual(lots[0]["open_lot_id"], "lot_high")

            intent_rth = OrderIntent(
                ref_id="ref_vz_rth",
                strategy_id="protection",
                model_version="nov12_test_v1",
                asset="equity",
                symbol="VZ",
                side="sell",
                effect="close",
                quantity=5,
                limit_price=46.50,
                stop_price=0.0,
                account_number="YOUR_RH_ACCOUNT_ID",
                market_hours="regular_hours",
                tax_lots=lots,
            )
            payload_rth = ExecutionService.payload(intent_rth)
            self.assertIn("tax_lots", payload_rth)
            self.assertEqual(payload_rth["tax_lots"], [{"open_lot_id": "lot_high", "quantity": "5"}])

            intent_all_day = OrderIntent(
                ref_id="ref_vz_24h",
                strategy_id="capital_recirculation_harvester",
                model_version="nov12_test_v1",
                asset="equity",
                symbol="VZ",
                side="sell",
                effect="close",
                quantity=5,
                limit_price=46.50,
                stop_price=0.0,
                account_number="YOUR_RH_ACCOUNT_ID",
                market_hours="all_day_hours",
                tax_lots=lots,
            )
            payload_all_day = ExecutionService.payload(intent_all_day)
            self.assertNotIn("tax_lots", payload_all_day, "tax_lots must be omitted in all_day_hours")

    def test_08b_unknown_submission_fallback_matching_and_option_fee_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            mem_db = Path(tmp) / "database" / "trading_memory.db"
            _init_memory_db(mem_db)

            created_ts = (datetime.now(timezone.utc) - timedelta(seconds=180)).isoformat()
            intent = OrderIntent(
                ref_id="client-uuid-ref-001",
                strategy_id="momentum_baseline",
                model_version="nov12_test_v1",
                asset="equity",
                symbol="AAPL",
                side="buy",
                effect="open",
                quantity=1,
                limit_price=355.67,
                stop_price=347.85,
                account_number="YOUR_RH_ACCOUNT_ID",
                market_hours="regular_hours",
            )
            ctrl.ledger.reserve(intent, RiskDecision(True, "ok", 355.67, 7.82))
            ctrl.ledger.update_intent(intent.ref_id, "unknown")
            with ctrl.ledger.transaction() as c:
                c.execute("UPDATE intents SET created_at=? WHERE ref_id=?", (created_ts, intent.ref_id))

            # Robinhood replaced ref_id with its internal order_check_id '01a1...' on accepted order
            rh_eq_order = {
                "id": "rh-order-aapl-1",
                "ref_id": "01a19999-replaced-by-rh",
                "symbol": "AAPL",
                "side": "buy",
                "state": "filled",
                "quantity": "1.0000",
                "cumulative_quantity": "1.0000",
                "price": "355.67",
                "average_price": "355.66",
                "fees": "0.00",
                "created_at": created_ts,
                "updated_at": created_ts,
            }
            rh_opt_close = {
                "id": "6af5d5d4-7586-4b22-b460-54ddd2ee4619",
                "chain_symbol": "F",
                "state": "filled",
                "direction": "credit",
                "quantity": "1.00000",
                "processed_quantity": "1.00000",
                "price": "0.52000000",
                "premium": "52.00000000",
                "processed_premium": "52",
                "trade_value_multiplier": "100.0000",
                "closing_strategy": "long_put",
                "created_at": "2026-11-12T15:05:56Z",
                "updated_at": "2026-11-12T15:05:57Z",
                "legs": [
                    {
                        "option_id": "opt_f_12p5",
                        "side": "sell",
                        "position_effect": "close",
                        "expiration_date": "2026-11-27",
                        "strike_price": "12.5000",
                        "option_type": "put",
                        "executions": [{"id": "exec_f_1", "price": "0.52", "quantity": "1.0", "timestamp": "2026-11-12T15:05:57Z"}],
                    }
                ],
            }

            ctrl.metadata = {"account_number": "YOUR_RH_ACCOUNT_ID", "agentic_allowed": True, "type": "limited_margin", "unsettled_funds": "0"}
            ctrl.broker.schemas = {
                "get_accounts": {},
                "get_equity_orders": {},
                "get_option_orders": {},
                "get_equity_positions": {},
                "get_option_positions": {},
                "get_portfolio": {},
                "get_equity_quotes": {},
            }
            ctrl.broker.pages = MagicMock(
                side_effect=lambda tool, args, key, **kw: (
                    [rh_eq_order] if tool == "get_equity_orders" else ([rh_opt_close] if tool == "get_option_orders" else [])
                )
            )
            ctrl.broker.call = MagicMock(
                side_effect=lambda tool, args=None: (
                    {"accounts": [ctrl.metadata]}
                    if tool == "get_accounts"
                    else (
                        {
                            "total_value": "3555.66",
                            "equity_value": "355.66",
                            "options_value": "0",
                            "cash": "3200.00",
                            "buying_power": {"buying_power": "3200.00"},
                        }
                        if tool == "get_portfolio"
                        else (
                            {"results": [{"symbol": "AAPL", "bid_price": "355.60", "ask_price": "355.70", "last_trade_price": "355.66", "updated_at": datetime.now(timezone.utc).isoformat()}]}
                            if tool == "get_equity_quotes"
                            else {"results": []}
                        )
                    )
                )
            )
            ctrl.reconcile()

            with ctrl.ledger.connect() as lconn:
                st_row = lconn.execute("SELECT state, broker_id FROM intents WHERE ref_id=?", (intent.ref_id,)).fetchone()
                cost_cnt = lconn.execute("SELECT COUNT(*) FROM costs").fetchone()[0]
            self.assertNotEqual(
                st_row[0],
                "rejected",
                "UnknownSubmission matched by symbol/side/qty/window must NOT be marked rejected when RH replaces ref_id",
            )
            self.assertGreaterEqual(cost_cnt, 1, "Option closing regulatory/ORF/TAF fees must be recorded in costs table")

    def test_08c_news_worker_live_spot_precedence_and_published_at_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp)
            root = Path(tmp)
            dstore = DiscoveryStore(root / "database" / "discovery.db")
            # Yesterday's stale bar close = $200.00
            dstore.upsert_bars(
                [
                    {
                        "symbol": "AAPL",
                        "as_of": "2026-11-11T00:00:00Z",
                        "received_at": "2026-11-11T22:00:00Z",
                        "source": "test",
                        "synthetic": False,
                        "open": 199.0,
                        "high": 201.0,
                        "low": 198.0,
                        "close": 200.0,
                        "volume": 10_000_000.0,
                    }
                ]
            )
            # Live control.db account / quote price = $228.50
            ctrl.ledger.set(
                "account",
                {
                    "positions": {
                        "AAPL": {
                            "quantity": 1.0,
                            "average_cost": 225.0,
                            "price": 228.50,
                            "market_value": 228.50,
                        }
                    }
                },
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            ctrl.store.append(
                "quotes",
                [
                    {
                        "symbol": "AAPL",
                        "bid": 228.45,
                        "ask": 228.55,
                        "last": 228.50,
                        "observed_at": now_iso,
                        "received_at": now_iso,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                ],
            )

            nw = NewsWorker(root)
            cache = nw._preload_spot_cache()
            resolved = nw._resolve_spot_price("AAPL", cache)
            self.assertAlmostEqual(
                resolved,
                228.50,
                places=2,
                msg="NewsWorker must prefer live control.db/quote spot ($228.50) over stale daily bar close ($200.00)",
            )

            cal = FeedSedimentCalibrator(db_path=str(root / "sediment.db"))
            dep = cal.record_feed_item(
                ticker="AAPL",
                source="reuters.com",
                headline="Apple launches next-gen silicon",
                sentiment_score=0.80,
                spot_price=228.50,
                published_at="2026-11-12T13:15:00+00:00",
            )
            self.assertEqual(dep.published_at, "2026-11-12T13:15:00+00:00")
            nw_src = inspect.getsource(NewsWorker)
            self.assertIn("published_at=", nw_src, "NewsWorker must pass upstream published_at into record_feed_item")

            recovered = parse_json_payload_with_retry(
                '{"results": [{"title": "truncated',
                retry_fn=lambda: '{"results": [{"title": "recovered"}]}',
            )
            self.assertEqual(recovered["results"][0]["title"], "recovered")

    def test_08d_research_service_et_date_guard_and_shadow_hurdle_and_schedulers(self):
        # (a) ResearchService behavioral ET date guard + pilot deduplication across repeated cycles
        rs_src = inspect.getsource(ResearchService)
        self.assertIn(
            "America/New_York",
            rs_src,
            "ResearchService daily bar filter must use America/New_York date so 19:00 EST does not ingest today's bar",
        )
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = _make_hermetic_controller(tmp, extra_cfg={"symbols": ["SPY", "AAPL"]})
            root = Path(tmp)
            et_today_str = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
            base_d = datetime.now(ZoneInfo("America/New_York")).date() - timedelta(days=230)
            mock_bars_by_sym = {}
            for sym_i, sym_n in enumerate(("SPY", "AAPL")):
                b_list = []
                px = 150.0 + sym_i * 20.0
                for k in range(220):
                    d_i = base_d + timedelta(days=k)
                    if d_i.isoformat() >= et_today_str:
                        break
                    px = px * (1.0012 if (k % 3 != 0) else 0.9985)
                    b_list.append(
                        {
                            "begins_at": f"{d_i.isoformat()}T00:00:00Z",
                            "open_price": f"{px * 0.998:.4f}",
                            "high_price": f"{px * 1.004:.4f}",
                            "low_price": f"{px * 0.996:.4f}",
                            "close_price": f"{px:.4f}",
                            "volume": "5000000",
                        }
                    )
                # Append an incomplete TODAY bar (e.g. when UTC has rolled past 00:00Z while ET is still et_today_str)
                b_list.append(
                    {
                        "begins_at": f"{et_today_str}T00:00:00Z",
                        "open_price": "999.00",
                        "high_price": "999.00",
                        "low_price": "999.00",
                        "close_price": "999.00",
                        "volume": "100",
                    }
                )
                mock_bars_by_sym[sym_n] = b_list

            mock_broker = MagicMock()
            mock_broker.schemas = {}
            mock_broker.call = MagicMock(
                side_effect=lambda tool, args=None: (
                    {
                        "results": [
                            {"symbol": s, "bars": mock_bars_by_sym[s]}
                            for s in (args or {}).get("symbols", [])
                            if s in mock_bars_by_sym
                        ]
                    }
                    if tool == "get_equity_historicals"
                    else {}
                )
            )
            rs = ResearchService(root, broker=mock_broker)
            et_today_d = datetime.now(ZoneInfo("America/New_York")).date()
            intra_now_utc = datetime(
                et_today_d.year, et_today_d.month, et_today_d.day, 11, 0, tzinfo=ZoneInfo("America/New_York")
            ).astimezone(timezone.utc)
            rs.cycle(now=intra_now_utc)
            wm = ctrl.ledger.get("bar_watermarks") or {}
            self.assertLess(
                wm.get("AAPL", ""),
                f"{et_today_str}T00:00:00Z",
                "Incomplete ET-today bar must never be ingested into bar_watermarks",
            )
            with ctrl.ledger.connect() as lconn:
                pilot_cnt_1 = lconn.execute("SELECT COUNT(*) FROM model_registry WHERE status='pilot'").fetchone()[0]
            rs.cycle(now=intra_now_utc)
            with ctrl.ledger.connect() as lconn:
                pilot_cnt_2 = lconn.execute("SELECT COUNT(*) FROM model_registry WHERE status='pilot'").fetchone()[0]
            self.assertEqual(
                pilot_cnt_1,
                pilot_cnt_2,
                "Repeated ResearchService cycles without new bars/advance must not register duplicate pilot models",
            )

        # (b) ShadowBook preserves 0.60 default when unconfigured, and honors configured shadow_entry_hurdle
        with tempfile.TemporaryDirectory() as tmp:
            now_dt = datetime(2026, 11, 12, 15, 30, tzinfo=timezone.utc)
            model = {"version": "sb_v1", "weights": [1.0], "mean": [0.0], "scale": [1.0], "intercept": 0.20}  # sigmoid(0.20) ~= 0.5498
            feats = {"AAPL": {"observed_at": now_dt.isoformat(), "features": [0.0]}}
            quotes = {"AAPL": {"symbol": "AAPL", "bid": 100.0, "ask": 100.05, "observed_at": now_dt.isoformat()}}
            sess = {"open": True, "session": "2026-11-12", "market_hours": "regular_hours"}

            base_cfg = {"quote_max_age_seconds": 60, "max_positions": 5, "cash_reserve_fraction": 0.05}
            led1 = Ledger(Path(tmp) / "sb_default.db")
            ShadowBook(led1, dict(base_cfg)).cycle(model, feats, quotes, sess, equity=5000.0, now=now_dt)
            self.assertEqual(len((led1.get("shadow_book:sb_v1") or {}).get("positions", {})), 0)

            led2 = Ledger(Path(tmp) / "sb_custom.db")
            ShadowBook(led2, {**base_cfg, "shadow_entry_hurdle": 0.52}).cycle(
                model, feats, quotes, sess, equity=5000.0, now=now_dt
            )
            self.assertEqual(len((led2.get("shadow_book:sb_v1") or {}).get("positions", {})), 1)

        # (c) PowerShell AST syntax & 25MB/50MB log rotation invariants on both supervisor scripts
        for ps_name in ("auto_scheduler.ps1", "discovery_scheduler.ps1"):
            ps_path = REPO_ROOT / ps_name
            txt = ps_path.read_text(encoding="utf-8")
            self.assertIn("26214400", txt, f"{ps_name} must rotate >25 MB logs pre-launch/on-exit")
            self.assertIn("52428800", txt, f"{ps_name} must cap >50 MB logs during continuous multi-day uptime")
            cmd = (
                f"$t=$null;$e=$null;"
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps_path}',[ref]$t,[ref]$e);"
                f"Write-Output $e.Count"
            )
            proc = subprocess.run(["pwsh", "-NoProfile", "-Command", cmd], capture_output=True, text=True, check=True)
            self.assertEqual(proc.stdout.strip(), "0", f"{ps_name} PowerShell AST parse failed: {proc.stderr}")

    # ------------------------------------------------------------------
    # 9. Glance Telemetry (Dep-Watch, ET DTE, Partial-Fill Close) & Campaign Skill Utilities
    # ------------------------------------------------------------------
    def test_09_glance_telemetry_et_dte_partial_fill_and_dep_watch(self):
        import glance.campaign_telemetry_server as cts
        from Options_Trading_Campaign.simulate_pretrade_order import (
            evaluate_broker_review,
            run_tests as run_pretrade_sim_tests,
        )
        from Options_Trading_Campaign.verify_gpu_pricer import evaluate_pricer, run_benchmark

        # (a) Dependency-aware hot reload watches trading_control/service.py & campaign_telemetry_server.py
        watched_resolved = {Path(p).resolve() for p in cts._WATCHED_DEPS}
        self.assertIn((REPO_ROOT / "glance" / "campaign_telemetry_server.py").resolve(), watched_resolved)
        self.assertIn((REPO_ROOT / "trading_control" / "service.py").resolve(), watched_resolved)
        self.assertTrue(math.isfinite(float(cts._WATCHED_MTIME)))
        self.assertGreaterEqual(float(cts._WATCHED_MTIME), float(cts._STARTUP_MTIME))

        # (b) & (c) Hermetic Glance widget checks: ET DTE after 19:00 EST, option_type fallback,
        # [ELIGIBLE] + Path EV rendering, and partial-fill + cancel option close visibility
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_path = Path(td)
            disc_db = td_path / "discovery.db"
            mem_db = td_path / "trading_memory.db"
            ctrl_db = td_path / "control.db"

            with closing(sqlite3.connect(disc_db)) as conn:
                conn.execute(
                    "CREATE TABLE option_research (contract_id TEXT PRIMARY KEY, payload TEXT, updated_at TEXT)"
                )
                hybrid_payload = {
                    "symbol": "NVDA",
                    "option_type": "put",  # no "type" key -> must fall back cleanly without "NONE"
                    "strike": 140.0,
                    "expiration": "2026-11-20",
                    "bid": 3.10,
                    "ask": 3.20,
                    "iv": 0.42,
                    "open_interest": 2500,
                    "volume": 640,
                    "greeks": {"delta": -0.38},
                    "gpu_mc_pop": 0.56,
                    "gpu_lsm_price": 3.28,
                    "gpu_pathwise_ev": 4.25,
                    "gpu_mc_cvar99": 320.0,
                    "exponential_upside_multiple": 2.4,
                    "liquidity_qualified": True,
                    "execution_eligible": True,
                    "cash_backed_fit": True,
                }
                conn.execute(
                    "INSERT INTO option_research VALUES ('cid_nvda_140p', ?, '2026-11-12T20:00:00Z')",
                    (json.dumps(hybrid_payload),),
                )
                conn.commit()

            with closing(sqlite3.connect(mem_db)) as conn:
                conn.execute(
                    """
                    CREATE TABLE options_positions (
                        symbol TEXT, option_type TEXT, strike REAL, expiration_date TEXT, quantity INTEGER,
                        average_open_price REAL, current_mark REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL,
                        high_watermark REAL, stop_loss REAL, take_profit REAL, delta REAL
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO options_positions VALUES ('O', 'put', 60.0, '2026-11-20', 1, 1.65, 1.70, 5.0, 3.03, 1.80, 1.15, 2.37, -0.55)"
                )
                conn.execute(
                    """
                    CREATE TABLE options_trades (
                        order_id TEXT, symbol TEXT, strike REAL, option_type TEXT, position_effect TEXT,
                        quantity INTEGER, limit_price REAL, fill_price REAL, status TEXT,
                        created_at TEXT, closed_at TEXT, realized_pnl REAL
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO options_trades VALUES (
                        'ord_acb_part', 'ACB', 5.0, 'call', 'close',
                        1, 0.25, 0.25, 'cancelled',
                        '2026-11-12T19:53:48Z', '2026-11-12T19:55:10Z', -15.0
                    )
                    """
                )
                conn.execute(
                    "CREATE TABLE live_positions (symbol TEXT, shares REAL, current_value REAL)"
                )
                conn.execute("INSERT INTO live_positions VALUES ('DIS', 4.0, 474.48)")
                conn.commit()

            with closing(sqlite3.connect(ctrl_db)) as conn:
                conn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute("CREATE TABLE broker_orders (updated_at TEXT, asset TEXT, payload TEXT)")
                partial_cancel_order = {
                    "chain_symbol": "ACB",
                    "quantity": "2.00000",
                    "processed_quantity": "1.00000",
                    "state": "cancelled",
                    "legs": [
                        {
                            "side": "sell",
                            "position_effect": "close",
                            "executions": [{"price": "0.25000000", "quantity": "1.00000"}],
                        }
                    ],
                }
                conn.execute(
                    "INSERT INTO broker_orders VALUES ('2026-11-12T19:55:10Z', 'option', ?)",
                    (json.dumps(partial_cancel_order),),
                )
                conn.commit()

            orig_db_dir = cts.DB_DIR
            try:
                cts.DB_DIR = td_path
                # 2026-11-13T02:00:00Z == 2026-11-12 21:00:00 EST -> 2026-11-20 is 8 DTE (NOT 7 DTE)
                opt_html = cts.render_options_widget(
                    now_utc=datetime(2026, 11, 13, 2, 0, tzinfo=timezone.utc)
                )
                self.assertIn("(8 DTE)", opt_html)
                self.assertNotIn("(7 DTE)", opt_html)
                self.assertIn("NVDA 2026-11-20 $140.00 PUT", opt_html)
                self.assertNotIn("NONE", opt_html)
                self.assertIn("[ELIGIBLE]", opt_html)
                self.assertIn("Path EV: $+4.25", opt_html)
                self.assertIn("eff_stop", opt_html)
                self.assertIn("max($0.15, 35% mid)", opt_html)

                # Clear open position so _collect_workflow_metrics surfaces the most recent closed option trade
                with closing(sqlite3.connect(mem_db)) as conn:
                    conn.execute("DELETE FROM options_positions")
                    conn.commit()
                wf_metrics = cts._collect_workflow_metrics()
                act_html = cts.render_actions_audit_widget()
            finally:
                cts.DB_DIR = orig_db_dir

            self.assertEqual(wf_metrics["active_opt_summary"], "0 Open (ACB $5C Closed @ $0.25)")
            self.assertIn("SELL 1.00 ACB @ $0.25", act_html)
            self.assertIn("cancelled (1/2 filled)", act_html)

        # (d) Integrated Options_Trading_Campaign utilities execute cleanly
        ok_clean, reason_clean = evaluate_broker_review({"order_checks": {}, "state": "unconfirmed"})
        self.assertTrue(ok_clean, reason_clean)
        ok_block, _ = evaluate_broker_review({"order_checks": {"EQUITY_NOT_ENOUGH_BP": "Insufficient BP"}})
        self.assertFalse(ok_block)
        sim_suite = run_pretrade_sim_tests()
        self.assertTrue(sim_suite.get("passed"))

        pricer_eval = evaluate_pricer(fast=True)
        self.assertTrue(pricer_eval.get("passed"))
        self.assertLess(float(pricer_eval["bs_error_pct"]), 2.0)
        self.assertEqual(int(pricer_eval["batched_steps"]), 64)
        self.assertGreater(float(pricer_eval["phys_pop"]), float(pricer_eval["rn_mc_pop"]))
        self.assertLess(float(pricer_eval["dte_0dte_3pm_yrs"]), 0.0005)
        bench_res = run_benchmark(fast=True)
        self.assertTrue(bench_res.get("passed"))


if __name__ == "__main__":
    unittest.main()
