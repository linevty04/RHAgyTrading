"""End-to-End Adversarial Integration & Quantitative 2026-11-24 Replay Verification Suite
for the ABTP Profit Maximization & Dynamic Discovery Architecture.

Exercises the REAL integrated production stack end-to-end (ZERO mocking of cross-module
interfaces, Account YOUR_RH_ACCOUNT_ID ONLY, zero live broker calls, isolated temp DBs, zero warnings
under `python -W always` in both `.venv-control` 3.10 and `.venv-ci` 3.12):

1. Quantitative Replay of 2026-11-24 `IREN 12/18 $14P x1` ($2.53 -> $2.77/$2.82 peak -> rollover)
   through REAL `option_sim_tracker` + `Controller.monitor_options` + `config.json`:
   proves IREN locks green profit instead of bleeding from +$24 to -$11/-$25.
2. Quantitative Replay of 2026-11-24 `MARA 12/11 $5.5P x3` ($0.69 -> $0.81/$0.82 peak -> rollover)
   through REAL `option_sim_tracker` + `Controller.monitor_options` + `config.json`:
   proves MARA captures materially more of its +$36 peak than historical +$18 ($0.75).
3. Quantitative Replay of 2026-11-24 `WULF 12/18 $11P` (+57% chase) & `INTC $50P` (+107% chase)
   through `options_worker` + `Controller.screen_entries` + `PortfolioGreekEngine`:
   proves exhaustion chases are blocked (`intraday_option_exhaustion`) and correlated crypto
   miners (`IREN` + `WULF`/`MARA`) respect `crypto_miners_beta` concentration caps while
   diversified puts (`ASTS`/`SLV`) are admitted.
4. Full 3-Slot Dynamic Discovery Flow:
   `universe_worker.enrich_discovery_candidate` -> `select_balanced_discovery_candidates` ->
   `options_worker.select_dynamic_discovery_option_symbols` -> `Controller.screen_entries` ->
   `RiskManager.evaluate` -> `PortfolioGreekEngine.evaluate_greek_admission`:
   proves all 3 non-core dynamic discovery symbols flow end-to-end without any 36-symbol drop
   or unknown-beta/cluster crash.
5. High-Score Regular Equity Intraday Sniper Lifecycle & Zero Unwind/Trim Loop:
   proves high-score equity enters ONLY on strong score & regime alignment, leverages
   `universe_worker` `scanner_tags`/`live_scanner_tags` bonus, survives `equity_unwind_mode`
   (`accelerated_two_wave`) AND `_propose_recirculation_trim` (even >30m later), and locks
   same-day profit via rapid TP / trailing ratchet / pre-close EOD lock (incl. 13:00 ET early close).
6. Quant Regression, Glance Telemetry & Safety Invariants:
   proves `execution.py` fail-closed `order_checks`, FINRA 4210 $2,000 floor, automatic
   14->7 DTE holiday rollback, tight-spread opening stop bypass, pre-holiday high-IV profit lock,
   strict crypto account `YOUR_CRYPTO_ACCOUNT_ID` quarantine, and Glance ABTP/Dynamic Discovery telemetry.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ENGINE_DIR = REPO_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from trading_control.calendar import get_effective_min_dte
from trading_control.option_sim_tracker import (
    close_option_anchor,
    predict_calibrated_option_ev,
    record_pretrade_option_anchor,
    refresh_and_persist_sim_calibration,
)
from trading_control.options_worker import (
    eval_option_eligibility,
    evaluate_contract,
    select_dynamic_discovery_option_symbols,
)
from trading_control.portfolio_greeks import (
    CRYPTO_MINERS_BETA_CLUSTER,
    PortfolioGreekEngine,
    resolve_symbol_beta,
    resolve_symbol_cluster,
)
from trading_control.risk import QUARANTINED_CRYPTO_ACCOUNT
from trading_control.service import Controller
from trading_control.types import OrderIntent
from trading_control.universe_worker import (
    enrich_discovery_candidate,
    select_balanced_discovery_candidates,
)

LIVE_CONFIG_PATH = REPO_ROOT / "trading_control" / "config.json"
BASELINE_MODEL_PATH = REPO_ROOT / "database" / "research" / "baseline_candidate.json"


def _make_isolated_controller(tmp_root: Path, broker=None, extra_cfg=None) -> Controller:
    (tmp_root / "database" / "research").mkdir(parents=True, exist_ok=True)
    (tmp_root / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
    cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    cfg["force_options_centric_in_tests"] = True
    cfg["force_sniper_in_tests"] = True
    if extra_cfg:
        cfg.update(extra_cfg)
    (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shutil.copy(BASELINE_MODEL_PATH, tmp_root / "database" / "research" / "baseline_candidate.json")
    from trading_control.discovery_store import DiscoveryStore
    DiscoveryStore(tmp_root / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
    )
    if broker is None:
        broker = MagicMock()
        broker.schemas = {
            "get_option_quotes": {},
            "review_option_order": {},
            "place_option_order": {},
            "review_equity_order": {},
            "place_equity_order": {},
            "get_quotes": {},
        }
    ctrl = Controller(tmp_root, broker=broker)
    ctrl._sim_anchors_bootstrapped = True
    ctrl._eq_sim_anchors_bootstrapped = True
    return ctrl


def _seed_giveback_calibration(mem_db: Path, ledger) -> dict:
    """Seeds recent MFE giveback history into isolated mem_db and runs REAL calibration."""
    now = datetime(2026, 11, 24, 15, 0, 0, tzinfo=timezone.utc)
    cases = [
        ("hist-1", "MARA", 1.00, 1.18, 1.02),  # 18% MFE -> +2% realized
        ("hist-2", "IREN", 2.00, 2.24, 1.92),  # 12% MFE -> -4% realized
        ("hist-3", "SOFI", 1.50, 1.71, 1.48),  # 14% MFE -> -1.33% realized
        ("hist-4", "RIOT", 1.20, 1.38, 1.24),  # 15% MFE -> +3.33% realized
    ]
    for idx, (cid, sym, fill_px, peak_px, exit_px) in enumerate(cases):
        ent = (now - timedelta(days=3 - idx // 2, hours=2)).isoformat()
        ex = (now - timedelta(days=3 - idx // 2, hours=1)).isoformat()
        record_pretrade_option_anchor(
            mem_db,
            order_id=f"ord-{cid}",
            ref_id=f"ref-{cid}",
            contract_id=cid,
            symbol=sym,
            option_type="put",
            strike=10.0,
            expiration_date="2026-12-18",
            quantity=1,
            limit_price=fill_px,
            candidate={
                "spot": 9.5,
                "dte_days": 20.0,
                "gpu_mc_price": fill_px + 0.02,
                "gpu_mc_pop": 0.47,
                "gpu_pathwise_ev": 4.0,
                "greeks": {"iv": 1.0, "delta": -0.50},
            },
            quote={
                "bid": fill_px - 0.01,
                "ask": fill_px + 0.01,
                "spot": 9.5,
                "iv": 1.0,
                "delta": -0.50,
                "dte": 20.0,
            },
            entry_ts=ent,
        )
        mfe_pct = round(((peak_px - fill_px) / fill_px) * 100.0, 3)
        with closing(sqlite3.connect(mem_db)) as conn, conn:
            conn.execute(
                "UPDATE option_sim_anchors SET peak_mark=?, mfe_pct=? WHERE contract_id=?",
                (peak_px, mfe_pct, cid),
            )
        close_option_anchor(
            mem_db,
            contract_id=cid,
            exit_price=exit_px,
            realized_pnl=round((exit_px - fill_px) * 100.0, 2),
            exit_reason="protection_profit" if exit_px > fill_px else "protection_stop",
            exit_ts=ex,
        )
    return refresh_and_persist_sim_calibration(mem_db, ledger=ledger, sniper_mode=True)


class TestABTPE2EIntegrationReplay(unittest.TestCase):
    # =========================================================================
    # 1. 2026-11-24 IREN $14P x1 Replay (End-to-End through Service + Sim)
    # =========================================================================

    def test_01_e2e_replay_iren_2026_11_24_locks_green_profit_through_full_stack(self) -> None:
        """
        Replays today's exact IREN 12/18 $14P x1 ($2.53 entry -> $2.77/$2.82 peak at 11:14-11:16 ET
        -> rollover at 11:21-11:22 ET) through the REAL integrated Controller.monitor_options +
        option_sim_tracker + config.json stack.
        Historical outcome: held through rollover, bled from +$24 bid to -$11 ($2.42) / -$25 ($2.28).
        Integrated ABTP outcome: locks green profit >= +$13..+$15 ($2.66-$2.68).
        """
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "516d28f2-a50a-4bf5-9964-a9d73a9a0d51"
            cur_tick: dict = {}
            placed_orders: list = []

            def _bcall(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {
                        "instrument_id": cid,
                        "bid_price": f"{cur_tick['bid']:.2f}",
                        "ask_price": f"{cur_tick['ask']:.2f}",
                        "delta": f"{cur_tick['delta']:.6f}",
                        "gamma": "0.088789",
                        "theta": "-0.035038",
                        "vega": "0.012956",
                        "implied_volatility": f"{cur_tick['iv']:.6f}",
                        "updated_at": cur_tick["ts"],
                    }}]}
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    placed_orders.append(dict(args))
                    return {"order": {"id": f"ord-iren-close-{len(placed_orders)}", "state": "filled"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.catalyst_score = lambda _s, *a, **kw: (-0.22, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set("regression_parameters:level2_options_momentum", {
                "strategy_name": "level2_options_momentum",
                "min_catalyst_score": 0.70, "rapid_tp_pct": 35.0, "post_spike_dip_exit_pct": 8.0, "stop_loss_pct": 25.0,
            })

            mem_db = root / "database" / "trading_memory.db"
            cal = _seed_giveback_calibration(mem_db, ctrl.ledger)
            self.assertLess(cal["abtp_tightness_factor"], 0.90)
            self.assertGreaterEqual(cal["mfe_giveback_events"], 2)

            base_now = datetime.now(timezone.utc)
            record_pretrade_option_anchor(
                mem_db,
                order_id="ord-iren-open",
                ref_id="ref-iren-open",
                contract_id=cid,
                symbol="IREN",
                option_type="put",
                strike=14.0,
                expiration_date=(base_now.date() + timedelta(days=24)).isoformat(),
                quantity=1,
                limit_price=2.53,
                candidate={
                    "spot": 12.705, "dte_days": 24.0, "sim_mu_eff": 0.03639,
                    "gpu_mc_price": 2.5207, "gpu_mc_pop": 0.4657,
                    "gpu_first_passage_tp_pop": 0.4657, "gpu_stop_out_prob": 0.5343,
                    "gpu_optimal_tp_pct": 50.0, "gpu_pathwise_ev": 4.36,
                    "greeks": {"iv": 1.345202, "delta": -0.536689, "gamma": 0.088789, "theta": -0.035038, "vega": 0.012956},
                },
                quote={
                    "bid": 2.52, "ask": 2.56, "spot": 12.705, "iv": 1.345202,
                    "delta": -0.536689, "gamma": 0.088789, "theta": -0.035038, "vega": 0.012956, "dte": 24.0,
                },
                nlp_score=-0.2182,
                fp_drift=-0.6339,
                entry_ts=(base_now - timedelta(minutes=50)).isoformat(),
            )

            iren_ticks = [
                # (spot, bid, ask, iv, delta, gpu_mc_px, gpu_pop, gpu_pw_ev)
                (12.270, 2.77, 2.82, 1.367, -0.574, 2.84, 0.580, 7.51),  # Peak: +9.49% bid / +10.47% mid (+$24 / +$26.50)
                (12.345, 2.73, 2.78, 1.365, -0.562, 2.77, 0.559, 4.00),  # Soften
                (12.426, 2.68, 2.73, 1.362, -0.548, 2.71, 0.528, 1.54),  # Rollover idx 68 (+$15 bid, pop_vel ~ -0.44/hr)
                (12.430, 2.66, 2.71, 1.360, -0.545, 2.69, 0.522, 1.10),  # Rollover idx 69 (+$13 bid, pop_vel ~ -0.54/hr)
                (12.600, 2.58, 2.63, 1.355, -0.520, 2.60, 0.470, 0.40),  # Continued fade (+$5 bid)
                (12.820, 2.42, 2.48, 1.340, -0.490, 2.44, 0.390, -0.50), # Historical bleed -$11
            ]

            exit_info = None
            for step_i, (spot, bid, ask, iv, delta, g_px, g_pop, g_ev) in enumerate(iren_ticks):
                cur_tick.clear()
                cur_tick.update({"ts": base_now.isoformat(), "bid": bid, "ask": ask, "iv": iv, "delta": delta})
                if step_i == 2:
                    # Backdate peak trajectory by 7m to match real 11:14 -> 11:21 ET rollover velocity
                    with closing(sqlite3.connect(mem_db)) as conn, conn:
                        conn.execute(
                            "UPDATE option_sim_trajectories SET observed_at=? WHERE contract_id=?",
                            ((base_now - timedelta(minutes=7)).isoformat(), cid),
                        )
                ctrl.ledger.set("option_discovery", {"candidates": [{
                    "contract_id": cid, "symbol": "IREN", "type": "put", "strike": 14.0,
                    "spot": spot, "gpu_ref_spot": spot, "gpu_ref_bid": bid, "gpu_ref_ask": ask,
                    "gpu_mc_price": g_px, "gpu_mc_pop": g_pop, "gpu_pathwise_ev": g_ev,
                    "gpu_stopped_cvar99": -45.0, "gpu_optimal_tp_pct": 50.0,
                }]})
                sess = {
                    "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                    "session": base_now.date().isoformat(),
                    "open_time": (base_now - timedelta(hours=2)).isoformat(),
                    "close": (base_now + timedelta(hours=4)).isoformat(),
                    "observed_at": base_now.isoformat(),
                }
                acct = {
                    "complete": True, "exposure_complete": True, "observed_at": base_now.isoformat(),
                    "account_type": "limited_margin", "limited_margin": True,
                    "equity": 3350.0, "cash": 2900.0, "buying_power": 2900.0,
                    "positions": {}, "orders": [],
                    "quotes": {"IREN": {"bid": spot - 0.01, "ask": spot + 0.01, "last_trade_price": spot}},
                    "option_positions": {cid: {
                        "symbol": "IREN", "side": "long", "quantity": 1, "average_premium": 2.53,
                        "expiration_date": (base_now.date() + timedelta(days=24)).isoformat(),
                        "option_type": "put", "strike_price": 14.0,
                        "created_at": (base_now - timedelta(minutes=50)).isoformat(),
                        "enable_sim_vs_reality": True,
                    }},
                }
                props = ctrl.monitor_options(acct, sess)
                if step_i == 0:
                    self.assertEqual(props, [], "IREN surging peak ($2.77/$2.82) should hold, not prematurely exit")
                elif props:
                    exit_info = (step_i, bid, props[0])
                    break

            self.assertIsNotNone(exit_info, "IREN rollover MUST trigger a green exit through integrated monitor_options")
            step_i, exit_bid, prop = exit_info
            realized_usd = round((exit_bid - 2.53) * 100.0, 2)
            self.assertGreater(realized_usd, 0.0, f"IREN must exit strictly GREEN, got ${realized_usd:+.2f}")
            self.assertGreaterEqual(realized_usd, 13.0, f"IREN should lock >= +$13 green on rollover, got ${realized_usd:+.2f} @ ${exit_bid:.2f}")
            self.assertGreaterEqual(realized_usd - (-11.0), 24.0, "IREN must improve PnL by >= +$24 vs historical -$11 bleed")
            self.assertEqual(prop["result"]["state"], "filled")

    # =========================================================================
    # 2. 2026-11-24 MARA $5.5P x3 Replay (End-to-End through Service + Sim)
    # =========================================================================

    def test_02_e2e_replay_mara_2026_11_24_captures_materially_more_of_36_peak(self) -> None:
        """
        Replays today's exact MARA 12/11 $5.5P x3 ($0.69 entry -> $0.81/$0.82 peak = +$36 bid ->
        rollover at $0.78/$0.77 with pop_vel=-0.24..-0.53/hr, c_edge=$0.68..$1.03) through REAL
        Controller.monitor_options + option_sim_tracker + config.json.
        Historical outcome: stayed in sim_runner_extension and exited at $0.75 (+$18.00 = 50% of peak).
        Integrated ABTP outcome: locks >= +$24.00..+$27.00 ($0.77-$0.78 = 67%-75% of peak).
        """
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "799ab8e5-76f4-440a-9cf6-3f8ec45f1f94"
            cur_tick: dict = {}

            def _bcall(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {
                        "instrument_id": cid,
                        "bid_price": f"{cur_tick['bid']:.2f}",
                        "ask_price": f"{cur_tick['ask']:.2f}",
                        "delta": f"{cur_tick['delta']:.6f}",
                        "gamma": "0.289376",
                        "theta": "-0.015486",
                        "vega": "0.004552",
                        "implied_volatility": f"{cur_tick['iv']:.6f}",
                        "updated_at": cur_tick["ts"],
                    }}]}
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-mara-close", "state": "filled"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.26, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set("regression_parameters:level2_options_momentum", {
                "strategy_name": "level2_options_momentum",
                "min_catalyst_score": 0.70, "rapid_tp_pct": 35.0, "post_spike_dip_exit_pct": 8.0, "stop_loss_pct": 25.0,
            })

            mem_db = root / "database" / "trading_memory.db"
            _seed_giveback_calibration(mem_db, ctrl.ledger)

            base_now = datetime.now(timezone.utc)
            record_pretrade_option_anchor(
                mem_db,
                order_id="ord-mara-open",
                ref_id="ref-mara-open",
                contract_id=cid,
                symbol="MARA",
                option_type="put",
                strike=5.5,
                expiration_date=(base_now.date() + timedelta(days=17)).isoformat(),
                quantity=3,
                limit_price=0.69,
                candidate={
                    "spot": 5.225, "dte_days": 17.0, "sim_mu_eff": -0.06407,
                    "gpu_mc_price": 0.6924, "gpu_mc_pop": 0.462,
                    "gpu_first_passage_tp_pop": 0.462, "gpu_stop_out_prob": 0.538,
                    "gpu_optimal_tp_pct": 50.0, "gpu_pathwise_ev": 1.43,
                    "greeks": {"iv": 1.200214, "delta": -0.513075, "gamma": 0.289376, "theta": -0.015486, "vega": 0.004552},
                },
                quote={
                    "bid": 0.69, "ask": 0.70, "spot": 5.225, "iv": 1.200214,
                    "delta": -0.513075, "gamma": 0.289376, "theta": -0.015486, "vega": 0.004552, "dte": 17.0,
                },
                nlp_score=0.262,
                fp_drift=-0.4011,
                entry_ts=(base_now - timedelta(minutes=45)).isoformat(),
            )

            mara_ticks = [
                # Peak surging: should HOLD at $0.81/$0.82 (+$36 bid)
                (5.020, 0.81, 0.82, 1.229, -0.577, 0.822, 0.670, 1.30),
                # Rollover idx 68: $0.78/$0.79 (+$27 bid, -4.3% off $0.815 mid HWM, pop_vel < -0.24, c_edge <= $1.03)
                (5.060, 0.78, 0.79, 1.220, -0.562, 0.786, 0.611, 0.90),
                # Rollover idx 69: $0.77/$0.78 (+$24 bid, pop_vel < -0.50, c_edge=$0.68)
                (5.090, 0.77, 0.78, 1.215, -0.555, 0.775, 0.592, 0.68),
                # Historical exit: $0.75 (+$18)
                (5.120, 0.75, 0.76, 1.210, -0.545, 0.754, 0.565, 0.50),
            ]

            exit_info = None
            for step_i, (spot, bid, ask, iv, delta, g_px, g_pop, g_ev) in enumerate(mara_ticks):
                cur_tick.clear()
                cur_tick.update({"ts": base_now.isoformat(), "bid": bid, "ask": ask, "iv": iv, "delta": delta})
                if step_i == 1:
                    with closing(sqlite3.connect(mem_db)) as conn, conn:
                        conn.execute(
                            "UPDATE option_sim_trajectories SET observed_at=? WHERE contract_id=?",
                            ((base_now - timedelta(minutes=8)).isoformat(), cid),
                        )
                ctrl.ledger.set("option_discovery", {"candidates": [{
                    "contract_id": cid, "symbol": "MARA", "type": "put", "strike": 5.5,
                    "spot": spot, "gpu_ref_spot": spot, "gpu_ref_bid": bid, "gpu_ref_ask": ask,
                    "gpu_mc_price": g_px, "gpu_mc_pop": g_pop, "gpu_pathwise_ev": g_ev,
                    "gpu_stopped_cvar99": -22.0, "gpu_optimal_tp_pct": 50.0,
                }]})
                sess = {
                    "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                    "session": base_now.date().isoformat(),
                    "open_time": (base_now - timedelta(hours=2)).isoformat(),
                    "close": (base_now + timedelta(hours=4)).isoformat(),
                    "observed_at": base_now.isoformat(),
                }
                acct = {
                    "complete": True, "exposure_complete": True, "observed_at": base_now.isoformat(),
                    "account_type": "limited_margin", "limited_margin": True,
                    "equity": 3350.0, "cash": 2900.0, "buying_power": 2900.0,
                    "positions": {}, "orders": [],
                    "quotes": {"MARA": {"bid": spot - 0.01, "ask": spot + 0.01, "last_trade_price": spot}},
                    "option_positions": {cid: {
                        "symbol": "MARA", "side": "long", "quantity": 3, "average_premium": 0.69,
                        "expiration_date": (base_now.date() + timedelta(days=17)).isoformat(),
                        "option_type": "put", "strike_price": 5.5,
                        "created_at": (base_now - timedelta(minutes=45)).isoformat(),
                        "enable_sim_vs_reality": True,
                    }},
                }
                props = ctrl.monitor_options(acct, sess)
                if step_i == 0:
                    self.assertEqual(props, [], "MARA surging peak ($0.81/$0.82) should hold, not prematurely exit")
                elif props:
                    exit_info = (step_i, bid, props[0])
                    break

            self.assertIsNotNone(exit_info, "MARA rollover MUST harvest profit before historical $0.75 bleed")
            step_i, exit_bid, prop = exit_info
            realized_usd = round((exit_bid - 0.69) * 100.0 * 3, 2)
            self.assertGreaterEqual(realized_usd, 24.0, f"MARA must capture >= +$24 (vs historical +$18), got +${realized_usd:.2f} @ ${exit_bid:.2f}")
            self.assertGreater(realized_usd, 18.0, "MARA must materially beat historical +$18.00 exit")
            self.assertEqual(prop["result"]["state"], "filled")

    # =========================================================================
    # 3. 2026-11-24 WULF +57% Exhaustion Chase & Crypto-Miner Cluster Cap
    # =========================================================================

    def test_03_e2e_replay_wulf_exhaustion_chase_and_crypto_miner_cluster_cap(self) -> None:
        cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8-sig"))
        afternoon_et = datetime(2026, 11, 24, 18, 23, 0, tzinfo=timezone.utc)  # 13:23 ET (exact WULF chase time)
        bear_reg = {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False}
        hist_rets = [-0.04, -0.02, -0.05, 0.01, -0.03] * 10

        # (a) options_worker evaluate_contract + eval_option_eligibility blocks WULF +57.8% & INTC +106.7%
        wulf_contract = {
            "id": "056d0fab-2c9a-4545-81d0-248995ea60fe",
            "chain_symbol": "WULF", "symbol": "WULF", "type": "put", "strike_price": "11.0", "expiration_date": "2026-12-18",
            "trade_value_multiplier": 100,
        }
        wulf_quote = {
            "bid_price": "2.00", "ask_price": "2.02", "previous_close_price": "1.28",
            "delta": "-0.6188", "gamma": "0.1322", "theta": "-0.0215", "vega": "0.0093",
            "implied_volatility": "1.1466", "volume": 1200, "open_interest": 3500,
            "updated_at": afternoon_et.isoformat(),
        }
        wulf_eval = evaluate_contract(wulf_contract, wulf_quote, spot=9.605, historical_returns=hist_rets, dte_days=24)
        self.assertAlmostEqual(wulf_eval["option_prev_close"], 1.28, places=2)
        self.assertGreater(wulf_eval["option_intraday_chg_pct"], 0.55)  # +57.8%
        wulf_eval.update({"dte_days": 24, "underlying_r1": -0.04, "gpu_mc_price": 2.08, "gpu_mc_pop": 0.4715, "gpu_mc_ev": 1.20, "gpu_pathwise_ev": 4.50})
        cal_sniper = {
            "sniper_mode": True,
            "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.1, "gpu_pathwise_ev": 0.9, "spread_usd": 0.0},
        }
        wulf_ok = eval_option_eligibility(
            wulf_eval,
            sym_name="WULF",
            cat_net=-0.71,
            opt_cal=cal_sniper,
            predict_calibrated_option_ev=predict_calibrated_option_ev,
            max_candidate_budget=400.0,
            std_candidate_budget=350.0,
            today_date=date(2026, 11, 24),
            sniper_mode=True,
            sniper_cfg=cfg,
            macro_regime=bear_reg,
            now_dt=afternoon_et,
        )
        self.assertFalse(wulf_ok)
        self.assertEqual(wulf_eval.get("rejection_reason"), "intraday_option_exhaustion")

        # Fresh IONQ (+5.9%) & moderate MARA (+32.1%) pass cleanly, with IONQ having 0 penalty < MARA penalty
        ionq_eval = evaluate_contract(
            {"id": "cid-ionq", "chain_symbol": "IONQ", "symbol": "IONQ", "type": "put", "strike_price": "25.0", "expiration_date": "2026-12-18", "trade_value_multiplier": 100},
            {
                "bid_price": "2.10", "ask_price": "2.14", "previous_close_price": "2.02",
                "delta": "-0.52", "gamma": "0.06", "theta": "-0.02", "vega": "0.02",
                "implied_volatility": "0.94", "volume": 900, "open_interest": 2200,
                "updated_at": afternoon_et.isoformat(),
            },
            spot=22.86, historical_returns=hist_rets, dte_days=24,
        )
        ionq_eval.update({"dte_days": 24, "underlying_r1": -0.02, "gpu_mc_price": 2.20, "gpu_mc_pop": 0.48, "gpu_mc_ev": 4.00, "gpu_pathwise_ev": 4.80})
        ionq_ok = eval_option_eligibility(
            ionq_eval, sym_name="IONQ", cat_net=-0.52, opt_cal=cal_sniper,
            predict_calibrated_option_ev=predict_calibrated_option_ev,
            max_candidate_budget=400.0, std_candidate_budget=350.0,
            today_date=date(2026, 11, 24), sniper_mode=True, sniper_cfg=cfg,
            macro_regime=bear_reg, now_dt=afternoon_et,
        )
        self.assertTrue(ionq_ok)
        self.assertEqual(ionq_eval.get("option_exhaustion_penalty"), 0.0)

        # Moderate MARA (+24.5%) passes cleanly under tightened 0.30 afternoon cap with penalty > IONQ (0.0),
        # while chased MARA (+32.1%) is now blocked as intraday_option_exhaustion
        mara_eval = evaluate_contract(
            {"id": "cid-mara", "chain_symbol": "MARA", "symbol": "MARA", "type": "put", "strike_price": "5.5", "expiration_date": "2026-12-11", "trade_value_multiplier": 100},
            {
                "bid_price": "0.65", "ask_price": "0.66", "previous_close_price": "0.53",
                "delta": "-0.51", "gamma": "0.28", "theta": "-0.015", "vega": "0.0045",
                "implied_volatility": "1.20", "volume": 2000, "open_interest": 8000,
                "updated_at": afternoon_et.isoformat(),
            },
            spot=5.225, historical_returns=hist_rets, dte_days=17,
        )
        mara_eval.update({"dte_days": 17, "underlying_r1": -0.03, "gpu_mc_price": 0.72, "gpu_mc_pop": 0.48, "gpu_mc_ev": 2.80, "gpu_pathwise_ev": 3.50})
        mara_ok = eval_option_eligibility(
            mara_eval, sym_name="MARA", cat_net=-0.30, opt_cal=cal_sniper,
            predict_calibrated_option_ev=predict_calibrated_option_ev,
            max_candidate_budget=400.0, std_candidate_budget=350.0,
            today_date=date(2026, 11, 24), sniper_mode=True, sniper_cfg=cfg,
            macro_regime=bear_reg, now_dt=afternoon_et,
        )
        self.assertTrue(mara_ok)
        self.assertGreater(mara_eval["option_exhaustion_penalty"], ionq_eval["option_exhaustion_penalty"])
        mara_chased = dict(mara_eval, ask=0.70, option_intraday_chg_pct=0.3208)
        mara_chased_ok = eval_option_eligibility(
            mara_chased, sym_name="MARA", cat_net=-0.30, opt_cal=cal_sniper,
            predict_calibrated_option_ev=predict_calibrated_option_ev,
            max_candidate_budget=400.0, std_candidate_budget=350.0,
            today_date=date(2026, 11, 24), sniper_mode=True, sniper_cfg=cfg,
            macro_regime=bear_reg, now_dt=afternoon_et,
        )
        self.assertFalse(mara_chased_ok)
        self.assertEqual(mara_chased.get("rejection_reason"), "intraday_option_exhaustion")

        # (b) Service-level defense-in-depth exhaustion guard also blocks WULF +57%
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            self.assertTrue(
                ctrl._check_option_intraday_exhaustion(
                    wulf_eval, ask_px=2.01, raw_q={"previous_close_price": "1.28"}, net_nlp=-0.71, mins_since_open=233.0
                )
            )
            self.assertFalse(
                ctrl._check_option_intraday_exhaustion(
                    ionq_eval, ask_px=2.14, raw_q={"previous_close_price": "2.02"}, net_nlp=-0.52, mins_since_open=233.0
                )
            )

        # (c) PortfolioGreekEngine unifies IREN/WULF/MARA into crypto_miners_beta and blocks stacking
        pg = PortfolioGreekEngine(cfg)
        for miner in ("IREN", "WULF", "MARA", "RIOT", "CLSK", "CIFR", "BITF", "HUT", "COIN", "MSTR", "IBIT"):
            self.assertEqual(resolve_symbol_cluster(miner, cfg), CRYPTO_MINERS_BETA_CLUSTER)
        acct_iren = {
            "equity": 3350.0, "cash": 2600.0, "buying_power": 2600.0, "session_date": "2026-11-24",
            "option_positions": {
                "cid-iren": {
                    "symbol": "IREN", "side": "long", "quantity": 1, "average_premium": 2.53,
                    "delta": -0.54, "theta": -0.035, "gamma": 0.088, "vega": 0.013,
                    "spot": 12.70, "theme": "ai_infrastructure",
                }
            },
        }
        g_sum = pg.calculate_portfolio_greeks(acct_iren)
        self.assertEqual(g_sum["cluster_counts"].get(CRYPTO_MINERS_BETA_CLUSTER), 1)

        wulf_intent = OrderIntent(
            "ref-wulf-stack", "YOUR_RH_ACCOUNT_ID", "option", "WULF", "buy", 1, 2.01, "open",
            "options_momentum_breakout", "options_breakout_v1", theme="ai_infrastructure",
            planned_loss=201.0, maximum_loss=201.0,
            quote={"dte": 24, "delta": -0.60, "theta": -0.02, "spot": 9.60, "session_date": "2026-11-24"},
            direction="debit",
        )
        ok_stack, rsn_stack, _ = pg.evaluate_greek_admission(g_sum, wulf_intent, acct_iren, regime="BEAR_DEFENSIVE")
        self.assertFalse(ok_stack)
        self.assertIn(CRYPTO_MINERS_BETA_CLUSTER, rsn_stack)

        # Diversified ASTS put IS admitted cleanly alongside IREN
        asts_intent = OrderIntent(
            "ref-asts-div", "YOUR_RH_ACCOUNT_ID", "option", "ASTS", "buy", 1, 2.20, "open",
            "options_momentum_breakout", "options_breakout_v1", theme="aerospace_defense",
            planned_loss=220.0, maximum_loss=220.0,
            quote={"dte": 24, "delta": -0.45, "theta": -0.03, "spot": 23.90, "session_date": "2026-11-24"},
            direction="debit",
        )
        ok_div, rsn_div, _ = pg.evaluate_greek_admission(g_sum, asts_intent, acct_iren, regime="BEAR_DEFENSIVE")
        self.assertTrue(ok_div, f"Diversified ASTS should pass alongside IREN, got: {rsn_div}")

    # =========================================================================
    # 4. Full 3-Slot Dynamic Discovery End-to-End Flow
    # =========================================================================

    def test_04_e2e_three_dynamic_discovery_slots_flow_discover_to_portfolio_greeks(self) -> None:
        """
        Verifies all 3 dynamic discovery option slots flow seamlessly from:
        universe_worker.enrich_discovery_candidate -> select_balanced_discovery_candidates ->
        options_worker.select_dynamic_discovery_option_symbols -> Controller.screen_entries ->
        RiskManager.evaluate -> PortfolioGreekEngine.evaluate_greek_admission
        with ZERO 36-symbol drop and ZERO unknown-beta/cluster crash.
        """
        cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8-sig"))
        core_36 = set(cfg["options_core_universe"])

        raw_cands = [
            {
                "symbol": "ANET", "name": "Arista Networks", "sources": ["liquid_universe"],
                "discovery_score": 88.0, "liquidity_qualified": True,
                "scanner": {"Last": "98.50", "% Change": "0.065", "Volume": "4200000", "Relative volume": "2.8", "Market cap": "30000000000"},
            },
            {
                "symbol": "CRWD", "name": "CrowdStrike Holdings", "sources": ["liquid_universe"],
                "discovery_score": 86.0, "liquidity_qualified": True,
                "scanner": {"Last": "265.00", "% Change": "-0.058", "Volume": "5100000", "Relative volume": "3.1", "Market cap": "65000000000"},
            },
            {
                "symbol": "DUOL", "name": "Duolingo Inc", "sources": ["liquid_universe"],
                "discovery_score": 84.0, "liquidity_qualified": True,
                "scanner": {"Last": "195.00", "% Change": "0.048", "Volume": "1900000", "Relative volume": "2.4", "Market cap": "8500000000"},
            },
            {
                "symbol": "SOFI", "name": "SoFi Technologies", "sources": ["unusual_options"],
                "discovery_score": 95.0, "liquidity_qualified": True,
                "scanner": {"Last": "15.00", "% Change": "0.05", "Volume": "12000000", "Relative volume": "3.0", "Market cap": "16000000000"},
            },
            {
                "symbol": "BTC-USD", "name": "Bitcoin", "sources": ["unusual_options"],
                "discovery_score": 99.0, "liquidity_qualified": True,
                "scanner": {"Last": "90000.0", "% Change": "0.04", "Volume": "900000", "Relative volume": "2.0"},
            },
            {
                "symbol": "PENY", "name": "Penny Corp", "sources": ["unusual_options"],
                "discovery_score": 90.0, "liquidity_qualified": True,
                "scanner": {"Last": "2.10", "% Change": "0.09", "Volume": "9000000", "Relative volume": "4.0", "Market cap": "250000000"},
            },
        ]
        live_tags_map = {
            "ANET": ["unusual_options", "intraday_momentum_options", "positive_movers"],
            "CRWD": ["unusual_options", "negative_movers"],
            "DUOL": ["unusual_options", "positive_movers"],
        }
        enriched = [
            enrich_discovery_candidate(c, live_scanners=live_tags_map.get(c["symbol"]), options_core_set=core_36)
            for c in raw_cands
        ]
        balanced = select_balanced_discovery_candidates(enriched, limit=36)

        dyn_syms = select_dynamic_discovery_option_symbols(
            discovery_candidates={"candidates": balanced},
            core_universe=list(core_36),
            macro_regime={"regime": "NEUTRAL_ROTATION", "is_bullish": False, "is_bearish": False},
            max_slots=int(cfg["dynamic_discovery_option_slots"]),
        )
        self.assertEqual(len(dyn_syms), 3, f"Expected exactly 3 dynamic discovery symbols, got {dyn_syms}")
        self.assertEqual(set(dyn_syms), {"ANET", "CRWD", "DUOL"})
        self.assertTrue(set(dyn_syms).isdisjoint(core_36))

        for sym in dyn_syms:
            cl = resolve_symbol_cluster(sym, cfg)
            beta = resolve_symbol_beta(sym, cluster=cl)
            self.assertTrue(cl.startswith("dynamic:") or cl.startswith("sector:"), f"Non-colliding cluster expected for {sym}, got {cl}")
            self.assertGreater(beta, 0.5)
            self.assertLess(beta, 3.0)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=21)).isoformat()

            for sym, opt_type, strike, spot in (
                ("ANET", "call", 100.0, 99.0),
                ("CRWD", "put", 260.0, 263.0),
                ("DUOL", "call", 195.0, 195.5),
            ):
                cid = f"cid-dyn-{sym.lower()}"
                submitted = []

                def _bcall(tool, args, _cid=cid, _sym=sym, _spot=spot, _ot=opt_type, _sub=submitted):
                    if tool == "get_option_quotes":
                        return {"results": [{"quote": {
                            "instrument_id": _cid,
                            "bid_price": "1.92", "ask_price": "2.00",
                            "previous_close_price": "1.75",
                            "delta": "0.52" if _ot == "call" else "-0.52",
                            "gamma": "0.04", "theta": "-0.03", "vega": "0.02",
                            "implied_volatility": "0.48", "updated_at": now_s,
                        }}]}
                    if tool == "get_quotes":
                        return {"quotes": [{
                            "symbol": _sym, "bid_price": f"{_spot - 0.02:.2f}", "ask_price": f"{_spot + 0.02:.2f}",
                            "last_trade_price": f"{_spot:.2f}",
                            "adjusted_previous_close": f"{(_spot * 0.99 if _ot == 'call' else _spot * 1.01):.2f}",
                            "updated_at": now_s,
                        }]}
                    if tool == "review_option_order":
                        return {"order_checks": {}}
                    if tool == "place_option_order":
                        _sub.append(dict(args))
                        return {"order": {"id": f"ord-dyn-{_sym}", "state": "confirmed"}}
                    return {}

                broker = MagicMock()
                broker.schemas = {
                    "get_option_quotes": {}, "get_quotes": {},
                    "review_option_order": {}, "place_option_order": {},
                }
                broker.call.side_effect = _bcall
                ctrl = _make_isolated_controller(root / sym, broker=broker)
                from trading_control.cli import authorize_policy
                authorize_policy(
                    ctrl.ledger,
                    ctrl.config,
                    version="options_breakout_v1",
                    asset="option",
                    strategy_id="options_momentum_breakout",
                    status="production",
                    reference=f"abtp_e2e_test_04_{sym}",
                )
                ctrl.catalyst_score = lambda _s, *a, _ot=opt_type, **kw: (0.65 if _ot == "call" else -0.65, None)
                ctrl.compute_market_regime = lambda *a, **kw: {"regime": "NEUTRAL_ROTATION", "is_bullish": False, "is_bearish": False}
                ctrl.ledger.set("option_sim_calibration", {
                    "sniper_mode": True,
                    "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.1, "gpu_pathwise_ev": 0.9, "spread_usd": 0.0},
                    "abtp_tightness_factor": 0.85,
                })
                ctrl.ledger.set("option_discovery", {
                    "observed_at": now_s,
                    "execution_eligible": True,
                    "dynamic_discovery_symbols": list(dyn_syms),
                    "candidates": [{
                        "contract_id": cid, "symbol": sym, "type": opt_type,
                        "strike": strike, "strike_price": strike, "expiration": exp_d,
                        "bid": 1.92, "ask": 2.00, "maker_entry_price": 1.95,
                        "option_prev_close": 1.75, "option_intraday_chg_pct": 0.1429,
                        "multiplier": 100, "long_maximum_loss_before_fees": 195.0,
                        "effective_min_outlay": 195.0, "recommended_min_contracts": 1,
                        "execution_eligible": True, "is_sweet_spot_manifold": True,
                        "discovery_source": "dynamic_discovery",
                        "theme": resolve_symbol_cluster(sym, cfg),
                        "spot": spot, "gpu_ref_spot": spot, "gpu_ref_bid": 1.92, "gpu_ref_ask": 2.00,
                        "gpu_ref_maker_px": 1.95, "gpu_mc_price": 2.12, "gpu_mc_pop": 0.56,
                        "gpu_pathwise_ev": 8.50, "gpu_stopped_cvar99": -40.0, "gpu_priced_at": now_s,
                        "historical_replay_mean_pnl": 14.0, "historical_replay_profit_fraction": 0.56,
                        "underlying_r1": 0.02 if opt_type == "call" else -0.02,
                        "greeks": {"delta": 0.52 if opt_type == "call" else -0.52, "gamma": 0.04, "theta": -0.03, "vega": 0.02, "iv": 0.48},
                    }],
                })
                acct = {
                    "complete": True, "exposure_complete": True, "observed_at": now_s,
                    "account_type": "limited_margin", "limited_margin": True,
                    "option_level": "option_level_2",
                    "equity": 3350.0, "cash": 3000.0, "buying_power": 3000.0,
                    "planned_risk": 0.0, "options_maximum_loss": 0.0, "options_value": 0.0,
                    "positions": {}, "option_positions": {}, "orders": [], "quotes": {},
                    "theme_exposure": {}, "option_exposure": {},
                }
                sess = {
                    "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                    "session": now_dt.date().isoformat(),
                    "open_time": (now_dt - timedelta(hours=1)).isoformat(),
                    "close": (now_dt + timedelta(hours=5)).isoformat(),
                }
                with patch("trading_control.service.market_session", return_value=sess):
                    props = ctrl.screen_entries(acct)
                self.assertTrue(len(submitted) >= 1, f"Dynamic discovery symbol {sym} MUST pass end-to-end admission, props={props}")

    # =========================================================================
    # 5. High-Score Regular Equity Intraday Sniper Lifecycle & Zero Unwind Loop
    # =========================================================================

    def test_05_e2e_high_score_equity_intraday_sniper_no_unwind_loop_and_daily_tp(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            placed = []

            def _bcall(tool, args):
                if tool == "review_equity_order":
                    return {"order_checks": {}}
                if tool == "place_equity_order":
                    placed.append(dict(args))
                    return {"order": {"id": f"ord-eq-{len(placed)}", "state": "filled"}}
                if tool == "get_quotes":
                    syms = args.get("symbols") or []
                    return {"quotes": [{
                        "symbol": s, "bid_price": "100.00", "ask_price": "100.08",
                        "last_trade_price": "100.04", "adjusted_previous_close": "97.50",
                        "updated_at": now_s,
                    } for s in syms]}
                return {}

            broker = MagicMock()
            broker.schemas = {
                "review_equity_order": {}, "place_equity_order": {},
                "get_quotes": {}, "cancel_equity_order": {},
            }
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(root, broker=broker)
            model_obj = json.loads(BASELINE_MODEL_PATH.read_text(encoding="utf-8"))
            ctrl.ledger.register_model(
                model_obj["version"], "production",
                {"walk_forward_mean": 0.032, "walk_forward_signals": 50, "conditional_net_return_by_symbol": {"ANET": 0.035, "WEAK": 0.015}},
            )

            # Enrich ANET via REAL universe_worker.enrich_discovery_candidate and confirm scanner_tags bonus works!
            anet_disc = enrich_discovery_candidate(
                {
                    "symbol": "ANET", "name": "Arista Networks", "sources": ["liquid_universe"],
                    "discovery_score": 88.0, "liquidity_qualified": True,
                    "scanner": {"Last": "100.04", "% Change": "0.026", "Volume": "3500000", "Relative volume": "2.6"},
                },
                live_scanners=["positive_movers", "unusual_volume"],
                options_core_set=set(ctrl.config["options_core_universe"]),
            )
            q_anet = {
                "symbol": "ANET", "bid": 100.00, "ask": 100.08, "last_trade_price": 100.04,
                "adjusted_previous_close": 97.50, "observed_at": now_s, "received_at": now_s,
                "source": "robinhood", "synthetic": False,
            }
            score_with_disc, _ = ctrl.compute_intraday_equity_max_profit_score(
                "ANET", 0.78, [0.03, 0.05, 0.025], q_anet,
                physics={"fokker_planck_pinn_drift": 0.025, "vwap_deviation": 0.01, "l2_obi": 0.22},
                quant_sim={"snell_optimal_return": 0.032, "mean_return": 0.015},
                net_nlp=0.55,
                market_regime={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False},
                discovery_item=anet_disc,
            )
            score_no_disc, _ = ctrl.compute_intraday_equity_max_profit_score(
                "ANET", 0.78, [0.03, 0.05, 0.025], q_anet,
                physics={"fokker_planck_pinn_drift": 0.025, "vwap_deviation": 0.01, "l2_obi": 0.22},
                quant_sim={"snell_optimal_return": 0.032, "mean_return": 0.015},
                net_nlp=0.55,
                market_regime={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False},
                discovery_item=None,
            )
            self.assertGreaterEqual(score_with_disc, 0.75)
            self.assertGreater(score_with_disc, score_no_disc, "universe_worker scanner_tags/live_scanner_tags MUST award disc_bonus")

            ctrl.ledger.set("discovery_candidates", {"candidates": [anet_disc]})
            ctrl.ledger.set("econophysics_signals", {"signals": {
                "ANET": {"fokker_planck_pinn_drift": 0.03, "vwap_deviation": 0.012, "l2_obi": 0.25},
                "WEAK": {"fokker_planck_pinn_drift": -0.02, "vwap_deviation": -0.02, "l2_obi": -0.30},
            }})
            ctrl.ledger.set("quant_simulations", {
                "ANET": {"snell_optimal_return": 0.035, "mean_return": 0.018},
                "WEAK": {"snell_optimal_return": 0.002, "mean_return": -0.005},
            })
            ctrl.ledger.set("momentum_features", {
                "ANET": {"features": [0.04, 0.08, 0.025], "observed_at": now_s},
                "WEAK": {"features": [-0.03, -0.04, 0.08], "observed_at": now_s},
            })
            ctrl.compute_bayesian_kelly_posterior = lambda sym, *a, **kw: 0.80 if sym == "ANET" else 0.55

            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "account_number": "YOUR_RH_ACCOUNT_ID", "account_type": "limited_margin", "limited_margin": True,
                "equity": 3350.0, "cash": 3000.0, "buying_power": 3000.0,
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "options_value": 0.0,
                "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {
                    "ANET": q_anet,
                    "WEAK": {**q_anet, "symbol": "WEAK", "bid": 40.0, "ask": 40.04, "last_trade_price": 40.02, "adjusted_previous_close": 41.0},
                },
                "theme_exposure": {}, "option_exposure": {},
            }
            sess = {
                "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=1)).isoformat(),
                "close": (now_dt + timedelta(hours=5)).isoformat(),
                "mins_to_close": 240.0,
            }
            # (a) BEAR_DEFENSIVE without extreme catalyst blocks even strong ANET
            ctrl.compute_market_regime = lambda *a, **kw: {"regime": "BEAR_DEFENSIVE", "is_bullish": False, "is_bearish": True}
            ctrl.catalyst_score = lambda sym, *a, **kw: (0.40, None)
            with patch("trading_control.service.market_session", return_value=sess):
                props_bear = ctrl.screen_entries(acct)
            self.assertEqual(props_bear, [], "BEAR_DEFENSIVE without >=0.70 catalyst must block equity entry")

            # (b) BULL_EXPANSION high-score ANET enters cleanly & registers in intraday_sniper_equities
            ctrl.compute_market_regime = lambda *a, **kw: {"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False}
            ctrl.catalyst_score = lambda sym, *a, **kw: (0.72, None) if sym == "ANET" else (-0.10, None)
            with patch("trading_control.service.market_session", return_value=sess):
                props_bull = ctrl.screen_entries(acct)
            self.assertEqual(len(props_bull), 1)
            self.assertEqual(props_bull[0]["symbol"], "ANET")
            self.assertEqual(props_bull[0]["strategy"], "high_score_equity_intraday")
            entry_qty = props_bull[0]["quantity"]
            entry_px = props_bull[0]["limit_price"]
            self.assertLessEqual(entry_qty * entry_px, 3350.0 * 0.16 + 0.01)
            self.assertIn("ANET", ctrl.ledger.get("intraday_sniper_equities") or {})

            # (c) ZERO buy-then-immediately-unwind loop: ANET survives accelerated_two_wave unwind
            # AND survives _propose_recirculation_trim (even 45 minutes later on option shortfall!)
            q_anet_hold = {**q_anet, "bid": round(entry_px * 1.009, 2), "ask": round(entry_px * 1.010, 2)}
            q_legacy = {
                "symbol": "LEGACY", "bid": 25.00, "ask": 25.04, "last_trade_price": 25.02,
                "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False,
            }
            acct_held = {
                **acct,
                "cash": 2600.0, "buying_power": 2600.0,
                "positions": {
                    "ANET": {
                        "symbol": "ANET", "quantity": float(entry_qty), "sellable": float(entry_qty),
                        "average_cost": entry_px, "market_value": round(entry_qty * q_anet_hold["bid"], 2),
                        "created_at": (now_dt - timedelta(minutes=45)).isoformat(),
                    },
                    "LEGACY": {
                        "symbol": "LEGACY", "quantity": 5.0, "sellable": 5.0,
                        "average_cost": 24.00, "market_value": 125.0,
                        "created_at": (now_dt - timedelta(days=3)).isoformat(),
                    },
                },
                "quotes": {"ANET": q_anet_hold, "LEGACY": q_legacy},
            }
            ctrl.quotes = lambda syms: {s: acct_held["quotes"][s] for s in syms if s in acct_held["quotes"]}

            unwind_props = ctrl.unwind_equities_for_options(acct_held, sess, quotes=acct_held["quotes"], mins_since_open=60.0)
            unwind_syms = {p["symbol"] for p in unwind_props}
            self.assertNotIn("ANET", unwind_syms, "Active intraday sniper equity MUST NEVER be force-unwound!")
            self.assertIn("LEGACY", unwind_syms, "Legacy non-sniper equity must still unwind normally")

            # Test recirculation trim protection (>30m after buy, up +0.9%, option cash shortfall!)
            acct_recirc_only_sniper = {
                **acct_held,
                "positions": {"ANET": acct_held["positions"]["ANET"]},
                "quotes": {"ANET": q_anet_hold},
            }
            recirc_res = ctrl._propose_recirculation_trim(
                acct_recirc_only_sniper, 100.0, "ASTS", 0.85, sess, "regular_hours", False, for_option=True
            )
            self.assertIsNone(recirc_res, "Active intraday sniper equity MUST NEVER be trimmed by _propose_recirculation_trim!")

            # (d) Same-day Daily Pre-Close Profit Lock on Black Friday 13:00 ET early close (12:40 ET = 20m to close)
            bf_now_utc = datetime(2026, 11, 27, 17, 40, 0, tzinfo=timezone.utc)
            q_anet_eod = {**q_anet, "bid": round(entry_px * 1.008, 2), "ask": round(entry_px * 1.009, 2)}
            acct_eod = {
                **acct_recirc_only_sniper,
                "quotes": {"ANET": q_anet_eod},
            }
            ctrl.quotes = lambda syms: {s: acct_eod["quotes"][s] for s in syms if s in acct_eod["quotes"]}
            sess_bf = {
                "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": "2026-11-27",
                "now": bf_now_utc.isoformat(),
                "open_time": "2026-11-27T14:30:00+00:00",
                "close": "2026-11-27T21:00:00+00:00",  # Calendar clamps to 13:00 ET!
            }
            eod_props = ctrl.monitor_protection(acct_eod, quotes=acct_eod["quotes"], session=sess_bf)
            eod_anet = [p for p in eod_props if p["symbol"] == "ANET"]
            self.assertEqual(len(eod_anet), 1, "Black Friday 12:40 ET (+0.8% green) must fire daily_eod_profit_lock")
            self.assertEqual(eod_anet[0]["reason"], "daily_eod_profit_lock")
            self.assertEqual(eod_anet[0]["result"]["state"], "filled")
            self.assertNotIn("ANET", ctrl.ledger.get("intraday_sniper_equities") or {})

    # =========================================================================
    # 6. Safety Invariants, Auto 14->7 DTE Rollback & Glance Telemetry
    # =========================================================================

    def test_06_safety_invariants_holiday_dte_rollback_and_glance_telemetry(self) -> None:
        cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8-sig"))

        # (a) Automatic Holiday DTE Guard: Thanksgiving week 2026-11-24 -> 14 DTE; post-holiday 2026-11-30 -> 7 DTE!
        self.assertEqual(get_effective_min_dte(7, config=cfg, ref_date=date(2026, 11, 24)), 14)
        self.assertEqual(get_effective_min_dte(7, config=cfg, ref_date=date(2026, 11, 30)), 7)

        # (b) Fail-closed execution.py order_checks & Crypto Account YOUR_CRYPTO_ACCOUNT_ID quarantine
        self.assertEqual(QUARANTINED_CRYPTO_ACCOUNT, "YOUR_CRYPTO_ACCOUNT_ID")
        self.assertEqual(cfg["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertFalse(cfg["crypto_trading_enabled"])
        self.assertTrue(cfg["open_cooldown_stop_bypass_enabled"])
        self.assertTrue(cfg["pre_holiday_profit_lock_enabled"])

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            broker = MagicMock()
            broker.schemas = {"review_equity_order": {}, "place_equity_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"order_checks": {"pdt_warning": "Blocked by broker check"}} if tool == "review_equity_order" else {}
            )
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.ledger.register_model("v1", "production", {"walk_forward_mean": 0.03, "walk_forward_signals": 50})
            now_s = datetime.now(timezone.utc).isoformat()
            q_ok = {
                "symbol": "ANET", "bid": 100.0, "ask": 100.05, "last_trade_price": 100.02,
                "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False,
            }
            acct_ok = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "account_number": "YOUR_RH_ACCOUNT_ID", "equity": 3350.0, "cash": 3000.0, "buying_power": 3000.0,
                "planned_risk": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "theme_exposure": {}, "option_exposure": {}, "quotes": {"ANET": q_ok},
            }
            # 1) Crypto account intent rejected immediately by RiskManager
            crypto_intent = OrderIntent(
                "ref-crypto-block", QUARANTINED_CRYPTO_ACCOUNT, "equity", "ANET", "buy", 1, 100.05, "open",
                "high_score_equity_intraday", "v1", theme="dynamic:ANET",
                expected_net_profit=5.0, stop_price=98.2, planned_loss=1.85,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=q_ok, market_hours="regular_hours",
            )
            dec_crypto = ctrl.executor.risk.evaluate(crypto_intent, acct_ok)
            self.assertFalse(dec_crypto.allowed)

            # 2) FINRA Rule 4210 $2,000 floor enforced on high_score_equity_intraday
            low_eq_acct = {**acct_ok, "equity": 1950.0, "cash": 1950.0, "buying_power": 1950.0}
            hs_intent = OrderIntent(
                "ref-finra-block", "YOUR_RH_ACCOUNT_ID", "equity", "ANET", "buy", 1, 100.05, "open",
                "high_score_equity_intraday", "v1", theme="dynamic:ANET",
                expected_net_profit=5.0, stop_price=98.2, planned_loss=1.85,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote=q_ok, market_hours="regular_hours",
            )
            dec_4210 = ctrl.executor.risk.evaluate(hs_intent, low_eq_acct)
            self.assertFalse(dec_4210.allowed)
            self.assertIn("FINRA 4210", dec_4210.reason)

            # 3) ExecutionService fails closed on non-empty review order_checks
            res_fc = ctrl.executor.submit(hs_intent, acct_ok)
            self.assertEqual(res_fc["state"], "blocked")
            placed_calls = [c for c in broker.call.call_args_list if c[0][0] == "place_equity_order"]
            self.assertEqual(placed_calls, [], "Fail-closed order_checks must NEVER invoke place_equity_order")

        # (c) Glance telemetry loader parses ABTP, dynamic discovery symbols, and effective DTE cleanly
        from glance import campaign_telemetry_server as cts
        tel_hol = cts._load_abtp_and_discovery_telemetry(cfg, ref_date=date(2026, 11, 24))
        tel_reg = cts._load_abtp_and_discovery_telemetry(cfg, ref_date=date(2026, 11, 30))
        self.assertEqual(tel_hol["dynamic_discovery_slots"], 3)
        self.assertEqual(tel_hol["effective_min_dte"], 14)
        self.assertTrue(tel_hol["holiday_dte_guard_active"])
        self.assertEqual(tel_reg["effective_min_dte"], 7)
        self.assertFalse(tel_reg["holiday_dte_guard_active"])
        self.assertTrue(tel_hol["abtp_enabled"])
        self.assertTrue(tel_hol["high_score_equity_intraday_enabled"])


if __name__ == "__main__":
    unittest.main()
