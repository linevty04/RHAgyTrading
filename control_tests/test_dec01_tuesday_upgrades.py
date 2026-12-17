"""Regression & E2E verification tests for the Dec 1, 2026 Tuesday P&L & adaptation upgrades.

Covers all 6 upgrades (P0-1 through P2):
1. P0-1: `ledger_halted` short-circuit fix — `position_budget_fit` stays populated while halted
   so GPU pricing (`gpu_enriched > 0`), BL P/Q, OSINT, and overnight playbook keep running while
   strictly forcing `execution_eligible = False`.
2. P0-2: Regime-aligned & OSINT-aware `build_opening_gap_grid_specs` (counter-regime cap in
   97% BULL_EXPANSION, hard exclusion of `osint_risk_veto`, OSINT boost) + OSINT dynamic discovery.
3. P0-3: `load_ci_signals_map` multi-horizon promotion of live Brier-calibrated `T2 daily_5d`
   over zero-skill `T2 intraday_1h`, preserving superior `T4 intraday_2h` Rank-IC.
4. P1-1a: Tight-spread (`<= 6%`) opening profit harvest (`sim_peak_harvest` / ratchet `>= +8%`)
   allowed during `09:30-09:35 ET` open cooldown; wide stub quotes remain blocked.
5. P1-1b: Narrow-spread `09:30-09:45 ET` urgent profit exit crosses directly to bid; wide-spread
   resting exit `maker_stage1` cancels on `12s` TTL OR `0.25%` adverse underlying move.
6. P1-1c: `09:35-09:45 ET` post-cooldown opening-flush stop requires 2 consecutive cycles while
   `-35%` catastrophe bypasses immediately.
7. P2-a: `accounting.risk_marks` off-hours `spike_confirmations` does not infinitely increment
   at 16:00 ET after a legitimate RTH drawdown (`eff_equity == last_eq`), while real off-hours
   +5% spikes still initialize `spike_candidate_at` cleanly.
8. P1-2 & P2-b: `apply_authorized_halt_resume(..., allow_manual_override=True, allow_weekly_reset=True)`
   audited weekly reset (still enforcing FINRA 4210 $2k, 15% drawdown, non-crypto quarantine)
   + `resume_epoch_at` keeping `evaluate_behavioral_tilt_state` NORMAL across next-morning open.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

from trading_control.accounting import risk_marks
from trading_control.behavioral_governor import evaluate_behavioral_tilt_state
from trading_control.ci_foundation_engine import load_ci_signals_map
from trading_control.downtime_playbook import (
    assemble_opening_gap_playbook,
    build_opening_gap_grid_specs,
)
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import ensure_option_sim_tables
from trading_control.options_worker import select_dynamic_discovery_option_symbols
from trading_control.risk import (
    QUARANTINED_CRYPTO_ACCOUNT,
    apply_authorized_halt_resume,
    build_authorized_resume_checkpoint,
)
from trading_control.service import Controller

ROOT_DIR = Path(__file__).resolve().parent.parent
LIVE_CFG_PATH = ROOT_DIR / "trading_control" / "config.json"


class TestDec01TuesdayUpgrades(unittest.TestCase):
    def _make_controller(self, root: Path, cfg_overrides: dict | None = None) -> Controller:
        (root / "database").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))
        cfg["mode"] = "live"
        cfg["account_number"] = "YOUR_RH_ACCOUNT_ID"
        if cfg_overrides:
            cfg.update(cfg_overrides)
        (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        broker = MagicMock()
        broker.schemas = {"cancel_option_order": {}, "place_option_order": {}}
        broker.call.return_value = {"id": "ord-1", "state": "filled"}
        return Controller(root, broker=broker)

    def test_01_p0_2_playbook_regime_alignment_and_osint_veto(self) -> None:
        # 13 bullish calls (12 clean + C12 OSINT-vetoed) + 12 bearish puts in 97% BULL_EXPANSION
        cands = []
        for i in range(13):
            sym_c = f"C{i:02d}"
            cands.append(
                {
                    "contract_id": f"cid-call-{i}",
                    "symbol": sym_c,
                    "type": "call",
                    "spot": 50.0,
                    "strike": 50.0,
                    "bid": 2.10,
                    "ask": 2.20,
                    "iv": 0.42,
                    "greeks": {"delta": 0.48, "iv": 0.42},
                    "open_interest": 3500,
                    "spread_fraction": 0.045,
                    "expiration": "2026-12-18",
                    "sim_mu_eff": 0.16,
                    "bl_pq_edge_ratio": 0.12,
                    "osint_bias": 0.65 if i == 0 else 0.10,
                    "osint_confidence": 0.80,
                    "osint_risk_veto": (i == 12),  # C12 vetoed by adverse 8-K
                }
            )
        for i in range(12):
            sym_p = f"P{i:02d}"
            cands.append(
                {
                    "contract_id": f"cid-put-{i}",
                    "symbol": sym_p,
                    "type": "put",
                    "spot": 50.0,
                    "strike": 50.0,
                    "bid": 2.10,
                    "ask": 2.20,
                    "iv": 0.42,
                    "greeks": {"delta": -0.48, "iv": 0.42},
                    "open_interest": 4500,
                    "spread_fraction": 0.040,
                    "expiration": "2026-12-18",
                    "sim_mu_eff": -0.05,
                    "osint_bias": 0.0,
                }
            )
        macro_bull = {"regime": "BULL_EXPANSION", "p_bull": 0.97, "p_bear": 0.02}

        # (a) Normal tilt in 97% BULL_EXPANSION -> puts capped at <= 25% (<= 4 of 16), C00 top-ranked, C12 vetoed
        specs = build_opening_gap_grid_specs(
            cands,
            gap_nodes=(0.0,),
            max_contracts=16,
            macro_regime=macro_bull,
            behavioral_tilt_state={"mode": "NORMAL", "require_regime_aligned": False},
        )
        self.assertEqual(len(specs), 16)
        n_calls = sum(1 for s in specs if s["option_type"] == "call")
        n_puts = sum(1 for s in specs if s["option_type"] == "put")
        self.assertGreaterEqual(n_calls, 12)
        self.assertLessEqual(n_puts, 4)
        picked_syms = [s["symbol"] for s in specs]
        self.assertEqual(picked_syms[0], "C00")
        self.assertNotIn("C12", picked_syms)
        self.assertAlmostEqual(specs[0]["mu_eff"], 0.16, places=4)
        self.assertAlmostEqual(specs[0]["osint_bias"], 0.65, places=4)

        # (b) CAPITAL_PRESERVATION (require_regime_aligned=True) -> 0 counter-regime puts among 11 non-vetoed calls
        specs_cp = build_opening_gap_grid_specs(
            cands,
            gap_nodes=(0.0,),
            max_contracts=10,
            macro_regime=macro_bull,
            behavioral_tilt_state={"mode": "CAPITAL_PRESERVATION", "require_regime_aligned": True},
        )
        self.assertEqual(sum(1 for s in specs_cp if s["option_type"] == "put"), 0)

        # (c) Assembled playbook persists mu_eff and osint_bias
        fake_res = [
            {"gpu_mc_price": 2.35, "gpu_lsm_price": 2.40, "gpu_pathwise_ev": 14.0, "gpu_mc_pop": 0.56, "gpu_snell_ev": 16.5}
            for _ in specs_cp
        ]
        pb = assemble_opening_gap_playbook(specs_cp, fake_res, target_session_date="2026-12-02")
        c00_pb = pb["contracts"]["cid-call-0"]
        self.assertAlmostEqual(c00_pb["mu_eff"], 0.16, places=4)
        self.assertAlmostEqual(c00_pb["osint_bias"], 0.65, places=4)

    def test_02_p0_2_dynamic_discovery_osint_veto_and_boost(self) -> None:
        cands = [
            {
                "symbol": "PLTR",
                "spot": 62.0,
                "market_cap": 130_000_000_000.0,
                "dollar_volume": 400_000_000.0,
                "pct_change": 0.025,
                "relative_volume": 1.6,
                "sources": ["unusual_options"],
            },
            {
                "symbol": "BADK",
                "spot": 40.0,
                "market_cap": 15_000_000_000.0,
                "dollar_volume": 120_000_000.0,
                "pct_change": 0.04,
                "relative_volume": 2.2,
                "sources": ["unusual_options", "intraday_momentum_options"],
            },
            {
                "symbol": "MEH",
                "spot": 35.0,
                "market_cap": 8_000_000_000.0,
                "dollar_volume": 80_000_000.0,
                "pct_change": 0.015,
                "relative_volume": 1.2,
                "sources": ["unusual_options"],
            },
        ]
        phys = {
            "PLTR": {"osint_bias": 0.58, "osint_confidence": 0.80, "osint_risk_veto": False},
            "BADK": {"osint_bias": 0.40, "osint_confidence": 0.95, "osint_risk_veto": True},
        }
        picked = select_dynamic_discovery_option_symbols(
            discovery_candidates=cands,
            core_universe=["SPY"],
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
            physics_map=phys,
            max_slots=2,
        )
        self.assertNotIn("BADK", picked)
        self.assertEqual(picked[0], "PLTR")

    def test_03_p0_3_load_ci_signals_map_promotes_live_daily5d_and_keeps_2h_rank_ic(self) -> None:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "trading_memory.db"
            with closing(sqlite3.connect(db)) as conn:
                conn.executescript(
                    """
                    CREATE TABLE ci_tactical_signals (
                        symbol TEXT, horizon_key TEXT, as_of TEXT, template_id TEXT,
                        spot REAL, q10 REAL, q20 REAL, q30 REAL, q40 REAL, q50 REAL,
                        q60 REAL, q70 REAL, q80 REAL, q90 REAL,
                        vol_current REAL, vol_q10 REAL, vol_q50 REAL, vol_q90 REAL,
                        continuation_prob REAL, short_dip_prob REAL, q30_short REAL,
                        analog_top_matches_json TEXT, hedge_weights_json TEXT,
                        local_conformal_mult REAL, crps_skill REAL, brier_skill REAL,
                        empirical_coverage_80 REAL, resolved_n INTEGER, effective_weight REAL,
                        promotion_mode TEXT
                    );
                    CREATE TABLE ci_calibration_state (
                        scope_key TEXT, horizon_key TEXT, updated_at TEXT,
                        crps_skill REAL, brier_skill REAL, platt_brier_skill REAL,
                        empirical_coverage_80 REAL, resolved_n INTEGER,
                        rank_ic REAL, platt_a REAL, platt_b REAL
                    );
                    """
                )
                # Populate 4 symbols so cross-sectional ci_rank_score z-scores are non-zero
                for idx, (sym, ret_1h, ret_2h, ret_5d) in enumerate(
                    [("AAA", 0.002, 0.015, 0.04), ("BBB", 0.000, 0.002, 0.01), ("CCC", -0.001, -0.005, -0.01), ("DDD", -0.002, -0.012, -0.03)]
                ):
                    for hz, tpl, ret in (
                        ("intraday_1h", "T2", ret_1h),
                        ("intraday_2h", "T4", ret_2h),
                        ("daily_5d", "T2", ret_5d),
                    ):
                        sp = 100.0
                        q50 = sp * (1.0 + ret)
                        conn.execute(
                            """INSERT INTO ci_tactical_signals VALUES (
                                ?,?,?,?, ?, ?,?,?,?,?, ?,?,?,?,
                                0.02,0.015,0.02,0.025, ?,0.25,99.0,'[]','{}',1.0, 0.03, 0.01, 0.80, 200, 0.5, 'CALIBRATED_LIVE'
                            )""",
                            (
                                sym, hz, now_iso, tpl, sp,
                                q50 * 0.96, q50 * 0.97, q50 * 0.98, q50 * 0.99, q50,
                                q50 * 1.01, q50 * 1.02, q50 * 1.03, q50 * 1.04,
                                0.62 if ret > 0 else 0.38,
                            ),
                        )
                # Exact Dec 1 live calibration profile:
                # T2 intraday_1h: eff_w > 0, brier_skill < 0 (dir_w=0), rank_ic=0.047 (rank_w=0)
                # T4 intraday_2h: crps=0.021, brier=-0.005, rank_ic=0.225 (rank_w>0.15)
                # T2 daily_5d:    crps=0.095, brier=+0.0775 (dir_w=1.0), rank_ic=0.124 (rank_w~0.057)
                conn.execute(
                    "INSERT INTO ci_calibration_state VALUES ('T2','intraday_1h',?, 0.0312, -0.0011, -0.0011, 0.8137, 325, 0.0473, 1.0, 0.0)",
                    (now_iso,),
                )
                conn.execute(
                    "INSERT INTO ci_calibration_state VALUES ('T4','intraday_2h',?, 0.0209, -0.0053, -0.0053, 0.8052, 271, 0.2250, 1.0, 0.0)",
                    (now_iso,),
                )
                conn.execute(
                    "INSERT INTO ci_calibration_state VALUES ('T2','daily_5d',?, 0.0947, 0.0775, 0.0392, 0.8240, 193, 0.1243, 1.0, 0.0)",
                    (now_iso,),
                )
                conn.commit()

            sig_map = load_ci_signals_map(db, max_age_intraday_s=1200.0, now_utc=now + timedelta(seconds=30))
            aaa = sig_map["AAA"]
            self.assertEqual(aaa["horizon_key"], "daily_5d")
            self.assertGreater(aaa["directional_weight"], 0.90)
            self.assertGreater(aaa["brier_skill"], 0.05)
            # Preserved superior T4 intraday_2h Rank-IC lane alongside daily_5d directional alpha
            self.assertEqual(aaa.get("ci_rank_horizon"), "intraday_2h")
            self.assertGreater(aaa["rank_weight"], 0.15)
            self.assertGreater(aaa["ci_rank_score"], 0.8)

            # Verify when intraday_1h DOES have positive brier_skill, intraday_1h remains primary
            with closing(sqlite3.connect(db)) as conn:
                conn.execute(
                    "UPDATE ci_calibration_state SET brier_skill=0.06, platt_brier_skill=0.06 WHERE scope_key='T2' AND horizon_key='intraday_1h'"
                )
                conn.commit()
            sig_map_live1h = load_ci_signals_map(db, max_age_intraday_s=1200.0, now_utc=now + timedelta(seconds=30))
            self.assertEqual(sig_map_live1h["AAA"]["horizon_key"], "intraday_1h")
            self.assertGreater(sig_map_live1h["AAA"]["directional_weight"], 0.20)

    def test_04_p1_1_opening_tight_profit_harvest_and_narrow_spread_instant_cross(self) -> None:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        # 150 seconds into session (09:32:30 ET — inside 5-min open cooldown!)
        session_open_cd = {
            "open": True,
            "is_extended": False,
            "session": now.date().isoformat(),
            "open_time": (now - timedelta(seconds=150)).isoformat(),
            "close": (now + timedelta(hours=6)).isoformat(),
        }
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(Path(td))
            ctrl.executor = MagicMock()
            ctrl.executor.submit.return_value = {"state": "submitted", "order_id": "oid-harv", "limit_price": 4.05}
            ctrl._is_live_runtime = lambda: True  # type: ignore[method-assign]

            def _broker_tight(tool, args=None):
                if tool == "get_option_quotes":
                    return {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": "cid-intc",
                                    "bid_price": "4.05",
                                    "ask_price": "4.15",
                                    "updated_at": now_iso,
                                    "implied_volatility": "0.45",
                                    "delta": "0.55",
                                }
                            }
                        ]
                    }
                return {}

            ctrl.broker.call.side_effect = _broker_tight

            # (a) INTC-style tight spread (bid=$4.05, ask=$4.15 -> 2.4% spread, +9.5% profit, peak=$4.30 -> ratchet triggered!)
            #     Must bypass 5-min open cooldown AND cross immediately at bid ($4.05) since spread == 2*tick ($0.10)
            acct_tight = {
                "equity": 3200.0,
                "cash": 2800.0,
                "limited_margin": True,
                "account_type": "limited_margin",
                "quotes": {"INTC": {"bid": 60.20, "ask": 60.22, "last_trade_price": 60.21}},
                "orders": [],
                "option_positions": {
                    "cid-intc": {
                        "symbol": "INTC",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 60.0,
                        "expiration_date": (now.date() + timedelta(days=17)).isoformat(),
                        "quantity": 1,
                        "average_premium": 3.70,
                        "bid": 4.05,
                        "ask": 4.15,
                        "mark_price": 4.10,
                        "iv": 0.45,
                        "delta": 0.55,
                        "created_at": (now - timedelta(days=1)).isoformat(),
                    }
                },
            }
            ctrl.ledger.set("option_peaks", {"cid-intc": 4.65})
            ctrl.ledger.set("option_mid_peaks", {"cid-intc": 4.65})
            props = ctrl.monitor_options(acct_tight, session_open_cd)
            self.assertEqual(len(props), 1)
            self.assertEqual(props[0]["reason"], "profit")
            self.assertEqual(props[0]["peg_stage"], "taker_stage2")
            self.assertAlmostEqual(props[0]["limit_price"], 4.05, places=2)

            # (b) Wide stub quote (bid=$4.05, ask=$4.85 -> 18% spread > 6%) MUST STAY BLOCKED in open cooldown
            ctrl2 = self._make_controller(Path(td) / "sub2")
            ctrl2.executor = MagicMock()
            ctrl2._is_live_runtime = lambda: True  # type: ignore[method-assign]
            ctrl2.broker.call.side_effect = lambda tool, args=None: (
                {
                    "results": [
                        {
                            "quote": {
                                "instrument_id": "cid-intc",
                                "bid_price": "4.05",
                                "ask_price": "4.85",
                                "updated_at": now_iso,
                                "implied_volatility": "0.45",
                                "delta": "0.55",
                            }
                        }
                    ]
                }
                if tool == "get_option_quotes"
                else {}
            )
            acct_wide = json.loads(json.dumps(acct_tight))
            acct_wide["option_positions"]["cid-intc"]["ask"] = 4.85
            acct_wide["option_positions"]["cid-intc"]["mark_price"] = 4.45
            ctrl2.ledger.set("option_peaks", {"cid-intc": 4.50})
            ctrl2.ledger.set("option_mid_peaks", {"cid-intc": 4.50})
            props_wide = ctrl2.monitor_options(acct_wide, session_open_cd)
            self.assertEqual(props_wide, [])

    def test_05_p1_1_exit_adverse_spot_cancel_and_open_flush_2cycle_stop_confirm(self) -> None:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        # 330 seconds into session (09:35:30 ET — inside 09:35-09:45 post-cooldown flush window!)
        session_flush = {
            "open": True,
            "is_extended": False,
            "session": now.date().isoformat(),
            "open_time": (now - timedelta(seconds=330)).isoformat(),
            "close": (now + timedelta(hours=6)).isoformat(),
        }
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(Path(td))
            ctrl.executor = MagicMock()
            ctrl.executor.submit.return_value = {"state": "submitted", "order_id": "oid-stop", "limit_price": 2.46}
            ctrl._is_live_runtime = lambda: True  # type: ignore[method-assign]
            ctrl.broker.call.side_effect = lambda tool, args=None: (
                {
                    "results": [
                        {
                            "quote": {
                                "instrument_id": "cid-uber",
                                "bid_price": "2.46",
                                "ask_price": "2.52",
                                "updated_at": now_iso,
                                "implied_volatility": "0.42",
                                "delta": "0.48",
                            }
                        }
                    ]
                }
                if tool == "get_option_quotes"
                else {}
            )

            # (a) UBER-style -26.6% opening flush at 09:35:30: Cycle 1 records confirmation (no exit yet),
            #     Cycle 2 confirms sustained stop and exits!
            acct_uber = {
                "equity": 3100.0,
                "cash": 2700.0,
                "limited_margin": True,
                "account_type": "limited_margin",
                "quotes": {"UBER": {"bid": 64.70, "ask": 64.74, "last_trade_price": 64.72}},
                "orders": [],
                "option_positions": {
                    "cid-uber": {
                        "symbol": "UBER",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 64.0,
                        "expiration_date": (now.date() + timedelta(days=17)).isoformat(),
                        "quantity": 1,
                        "average_premium": 3.35,
                        "bid": 2.46,
                        "ask": 2.52,
                        "mark_price": 2.49,
                        "iv": 0.42,
                        "delta": 0.48,
                        "created_at": (now - timedelta(days=1)).isoformat(),
                    }
                },
            }
            p1 = ctrl.monitor_options(acct_uber, session_flush)
            self.assertEqual(p1, [], "Single-tick 09:35 opening flush should wait 1 confirmation cycle")
            self.assertEqual((ctrl.ledger.get("option_stop_confirmations") or {}).get("cid-uber"), 1)

            p2 = ctrl.monitor_options(acct_uber, session_flush)
            self.assertEqual(len(p2), 1, "Second consecutive stop cycle must fire protection stop")
            self.assertEqual(p2[0]["reason"], "stop")

            # (b) Catastrophe -38% flush bypasses 2-cycle delay immediately on Cycle 1
            ctrl_cat = self._make_controller(Path(td) / "cat")
            ctrl_cat.executor = MagicMock()
            ctrl_cat.executor.submit.return_value = {"state": "submitted", "order_id": "oid-cat", "limit_price": 2.05}
            ctrl_cat._is_live_runtime = lambda: True  # type: ignore[method-assign]
            ctrl_cat.broker.call.side_effect = lambda tool, args=None: (
                {
                    "results": [
                        {
                            "quote": {
                                "instrument_id": "cid-uber",
                                "bid_price": "2.05",
                                "ask_price": "2.11",
                                "updated_at": now_iso,
                                "implied_volatility": "0.42",
                                "delta": "0.48",
                            }
                        }
                    ]
                }
                if tool == "get_option_quotes"
                else {}
            )
            acct_cat = json.loads(json.dumps(acct_uber))
            acct_cat["option_positions"]["cid-uber"]["bid"] = 2.05
            acct_cat["option_positions"]["cid-uber"]["ask"] = 2.11
            acct_cat["option_positions"]["cid-uber"]["mark_price"] = 2.08
            p_cat = ctrl_cat.monitor_options(acct_cat, session_flush)
            self.assertEqual(len(p_cat), 1)
            self.assertEqual(p_cat[0]["reason"], "stop")

            # (c) Mid-session resting maker_stage1 exit cancels IMMEDIATELY on >=0.25% adverse spot move (even at age=3s < 12s)
            ctrl_adv = self._make_controller(Path(td) / "adv")
            ctrl_adv.executor = MagicMock()
            ctrl_adv.executor.submit.return_value = {"state": "submitted", "order_id": "oid-repeg", "limit_price": 4.05}
            ctrl_adv._is_live_runtime = lambda: True  # type: ignore[method-assign]
            cancelled_ids = []

            def _broker_adv(tool, args=None):
                if tool == "get_option_quotes":
                    return {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": "cid-intc-adv",
                                    "bid_price": "4.05",
                                    "ask_price": "4.30",
                                    "updated_at": now_iso,
                                    "implied_volatility": "0.45",
                                    "delta": "0.55",
                                }
                            }
                        ]
                    }
                if tool == "cancel_option_order":
                    cancelled_ids.append((args or {}).get("order_id"))
                    return {"id": (args or {}).get("order_id"), "state": "cancelled"}
                return {}

            ctrl_adv.broker.call.side_effect = _broker_adv
            session_mid = {
                "open": True,
                "is_extended": False,
                "session": now.date().isoformat(),
                "open_time": (now - timedelta(hours=2)).isoformat(),
                "close": (now + timedelta(hours=4)).isoformat(),
            }
            acct_adv = {
                "equity": 3200.0,
                "cash": 2800.0,
                "limited_margin": True,
                "account_type": "limited_margin",
                "quotes": {"INTC": {"bid": 60.50, "ask": 60.52, "last_trade_price": 60.51}},
                "orders": [],
                "option_positions": {
                    "cid-intc-adv": {
                        "symbol": "INTC",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 60.0,
                        "expiration_date": (now.date() + timedelta(days=17)).isoformat(),
                        "quantity": 1,
                        "average_premium": 3.70,
                        "bid": 4.05,
                        "ask": 4.30,
                        "mark_price": 4.175,
                        "iv": 0.45,
                        "delta": 0.55,
                        "created_at": (now - timedelta(days=1)).isoformat(),
                    }
                },
            }
            ctrl_adv.ledger.set("option_peaks", {"cid-intc-adv": 4.65})
            ctrl_adv.ledger.set("option_mid_peaks", {"cid-intc-adv": 4.65})
            p_m1 = ctrl_adv.monitor_options(acct_adv, session_mid)
            self.assertEqual(len(p_m1), 1)
            self.assertEqual(p_m1[0]["peg_stage"], "maker_stage1")
            # Record that maker_stage1 is resting at $4.15 (only 3s old), and simulate underlying dropping -0.4% ($60.51 -> $60.25)
            import uuid as _u_adv
            base_r = str(_u_adv.uuid5(_u_adv.NAMESPACE_URL, "YOUR_RH_ACCOUNT_IDcid-intc-advprofit3.7"))
            maker_r = str(_u_adv.uuid5(_u_adv.NAMESPACE_URL, base_r + ":maker_peg"))
            with ctrl_adv.ledger.transaction() as _ic:
                _ic.execute(
                    "INSERT OR REPLACE INTO intents (ref_id, payload, state, broker_id, cash, risk, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                    (maker_r, json.dumps({"symbol": "INTC"}), "submitted", "oid-m1", 0.0, 0.0, now_iso, now_iso),
                )
            acct_adv["quotes"]["INTC"] = {"bid": 60.24, "ask": 60.26, "last_trade_price": 60.25}
            acct_adv["orders"] = [
                {
                    "id": "oid-m1",
                    "state": "confirmed",
                    "price": "4.15",
                    "created_at": (now - timedelta(seconds=3)).isoformat(),
                    "legs": [{"option_id": "cid-intc-adv", "position_effect": "close"}],
                }
            ]
            p_m2 = ctrl_adv.monitor_options(acct_adv, session_mid)
            self.assertIn("oid-m1", cancelled_ids, "Resting maker_stage1 exit must cancel immediately on >=0.25% adverse spot drop")
            self.assertEqual(len(p_m2), 1)
            self.assertEqual(p_m2[0]["peg_stage"], "taker_stage2")

    def test_06_p2_accounting_no_infinite_spike_loop_after_rth_loss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "control.db")
            cfg = {"daily_loss_fraction": 0.03, "weekly_loss_fraction": 0.06, "drawdown_fraction": 0.15}
            # RTH open at $3194.53
            risk_marks(ledger, cfg, 3194.53, "2026-12-01T14:30:00+00:00", 0.0, options_value=0.0)
            # Legitimate RTH loss down to $3096.37 (-3.07%)
            m_rth = risk_marks(ledger, cfg, 3096.37, "2026-12-01T14:36:36+00:00", 0.0, options_value=0.0)
            self.assertEqual(m_rth["spike_confirmations"], 0)
            # After 16:00 ET (21:05Z -> 23:30Z), equity stays flat at $3096.37 — MUST NOT increment spike_confirmations!
            for mins in (5, 10, 15, 60, 120):
                m_ah = risk_marks(
                    ledger,
                    cfg,
                    3096.37,
                    (datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc) + timedelta(minutes=mins)).isoformat(),
                    0.0,
                    options_value=0.0,
                )
                self.assertEqual(m_ah["spike_confirmations"], 0)
                self.assertIsNone(m_ah["spike_candidate_at"])

            # Genuine off-hours +5% stub spike STILL gets filtered AND initializes spike_candidate_at!
            m_sp = risk_marks(ledger, cfg, 3260.0, "2026-12-01T23:40:00+00:00", 0.0, options_value=0.0)
            self.assertEqual(m_sp["spike_confirmations"], 1)
            self.assertIsNotNone(m_sp["spike_candidate_at"])

    def test_07_p1_2_audited_weekly_resume_and_next_morning_normal_tilt(self) -> None:
        cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))
        cfg["account_number"] = "YOUR_RH_ACCOUNT_ID"
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "control.db")
            marks = {
                "day": "2026-12-01",
                "week": "2026-49",
                "day_start": 3194.53,
                "week_start": 3306.37,
                "peak": 3485.88,
                "baseline": 3772.66,
                "flows": 500.0,
                "last_equity": 3096.37,
                "day_pnl": -98.16,
                "week_pnl": -210.0,
                "drawdown": 389.51,
                "spike_confirmations": 1091,
                "spike_candidate_at": None,
            }
            halt = {"at": "2026-12-01T23:38:00+00:00", "reasons": ["day_pnl limit exceeded", "week_pnl limit exceeded"]}
            ledger.set("risk_marks", marks)
            ledger.set("halt", halt)
            ledger.set("account", {"account_number": "YOUR_RH_ACCOUNT_ID", "equity": 3096.37})

            # (a) Default (allow_weekly_reset=False) STILL strictly blocks weekly breach
            with self.assertRaises(ValueError):
                apply_authorized_halt_resume(ledger, cfg, current_equity=3096.37, allow_manual_override=True)

            # (b) Quarantined crypto account STILL rejected even with allow_weekly_reset=True
            with self.assertRaises(ValueError):
                build_authorized_resume_checkpoint(
                    marks,
                    halt,
                    3096.37,
                    cfg={**cfg, "account_number": QUARANTINED_CRYPTO_ACCOUNT},
                    allow_manual_override=True,
                    allow_weekly_reset=True,
                )

            # (c) Drawdown >= 15% STILL strictly rejected even with allow_weekly_reset=True
            with self.assertRaises(ValueError):
                build_authorized_resume_checkpoint(
                    marks,
                    halt,
                    2900.0,  # (3485.88 - 2900)/3485.88 = 16.8% > 15%
                    cfg=cfg,
                    allow_manual_override=True,
                    allow_weekly_reset=True,
                )

            # (d) Authorized weekly reset succeeds cleanly, clears halt, sets resume_epoch_at & audits pre_resume_week_start
            res_ts = "2026-12-01T23:55:00+00:00"
            out = apply_authorized_halt_resume(
                ledger,
                cfg,
                current_equity=3096.37,
                observed_at=res_ts,
                reason="dec01_post_fix_clean_checkpoint",
                allow_manual_override=True,
                allow_weekly_reset=True,
            )
            self.assertTrue(out["resumed"])
            self.assertTrue(out["weekly_reset"])
            self.assertIsNone(ledger.get("halt"))
            rm_after = ledger.get("risk_marks")
            self.assertAlmostEqual(rm_after["day_start"], 3096.37, places=2)
            self.assertAlmostEqual(rm_after["week_start"], 3096.37, places=2)
            self.assertAlmostEqual(rm_after["pre_resume_week_start"], 3306.37, places=2)
            self.assertEqual(rm_after["spike_confirmations"], 0)
            self.assertEqual(rm_after["resume_epoch_at"], res_ts)

            # (e) Next morning Wed 2026-12-02 09:32 ET (within 24h of Tue 09:35 stops):
            #     resume_epoch_at keeps tilt NORMAL (size_mult=1.0), yet a new post-resume stop immediately triggers CAUTION
            mem_db = Path(td) / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as conn:
                ensure_option_sim_tables(conn)
                conn.execute(
                    """INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date, entry_ts,
                        status, exit_ts, exit_reason, realized_pnl
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    ("anc-uber", "cid-uber", "UBER", "call", 64.0, "2026-12-18", "2026-11-30T18:30:00+00:00",
                     "closed", "2026-12-01T14:35:25+00:00", "protection_stop", -89.0),
                )
                conn.commit()
            wed_open = datetime(2026, 12, 2, 14, 32, 0, tzinfo=timezone.utc)
            tilt_wed = evaluate_behavioral_tilt_state(
                mem_db, account={"equity": 3096.37}, risk_marks=rm_after, now_utc=wed_open
            )
            self.assertEqual(tilt_wed["mode"], "NORMAL")
            self.assertEqual(tilt_wed["size_mult"], 1.0)
            self.assertEqual(tilt_wed["consecutive_opt_losses"], 0)

            with closing(sqlite3.connect(mem_db)) as conn:
                conn.execute(
                    """INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date, entry_ts,
                        status, exit_ts, exit_reason, realized_pnl
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    ("anc-new", "cid-new", "GM", "call", 55.0, "2026-12-18", "2026-12-02T14:46:00+00:00",
                     "closed", "2026-12-02T15:05:00+00:00", "protection_stop", -45.0),
                )
                conn.commit()
            tilt_new_stop = evaluate_behavioral_tilt_state(
                mem_db,
                account={"equity": 3051.37},
                risk_marks=rm_after,
                now_utc=datetime(2026, 12, 2, 15, 6, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(tilt_new_stop["mode"], "CAUTION")
            self.assertEqual(tilt_new_stop["size_mult"], 0.75)

    def test_08_p0_1_halted_options_worker_populates_budget_fit_and_keeps_exec_blocked(self) -> None:
        # Verify OptionsWorker.cycle() while ledger_halted=True STILL computes position_budget_fit
        # and runs GPU enrichment (gpu_enriched > 0) while strictly forcing execution_eligible=False!
        import sys as _sys_t8
        from unittest.mock import patch
        from trading_control.options_worker import OptionsWorker

        camp_p = str(ROOT_DIR / "Options_Trading_Campaign")
        if camp_p not in _sys_t8.path:
            _sys_t8.path.append(camp_p)

        now_iso = datetime.now(timezone.utc).isoformat()
        exp_str = (datetime.now(timezone.utc).date() + timedelta(days=17)).isoformat()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))
            cfg["options_core_universe"] = ["GM"]
            cfg["dynamic_discovery_option_slots"] = 0
            cfg["downtime_gap_playbook_enabled"] = False
            cfg["next_session_battle_plan_enabled"] = False
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            disc_cfg_src = ROOT_DIR / "trading_control" / "discovery_config.json"
            if disc_cfg_src.exists():
                (root / "trading_control" / "discovery_config.json").write_text(
                    disc_cfg_src.read_text(encoding="utf-8-sig"), encoding="utf-8"
                )
            else:
                (root / "trading_control" / "discovery_config.json").write_text("{}", encoding="utf-8")

            broker = MagicMock()
            broker.schemas = {
                "get_equity_quotes": {},
                "get_option_chains": {},
                "get_option_instruments": {},
                "get_option_quotes": {},
            }

            def _fake_call(tool, args=None):
                if tool == "get_equity_quotes":
                    return {
                        "results": [
                            {
                                "symbol": "GM",
                                "state": "active",
                                "has_traded": True,
                                "bid_price": "55.00",
                                "ask_price": "55.02",
                                "last_trade_price": "55.01",
                                "previous_close": "54.50",
                                "venue_bid_time": now_iso,
                                "venue_ask_time": now_iso,
                                "venue_last_trade_time": now_iso,
                                "updated_at": now_iso,
                            }
                        ]
                    }
                if tool == "get_option_chains":
                    return {"chains": [{"id": "ch-gm", "symbol": "GM", "can_open_position": True, "trade_value_multiplier": "100.0", "expiration_dates": [exp_str], "min_ticks": {"cutoff_price": 3.0, "below_tick": 0.01, "above_tick": 0.05}}]}
                if tool == "get_option_instruments":
                    inst = [{"id": "cid-gm-55c", "symbol": "GM", "chain_symbol": "GM", "type": "call", "strike_price": "55.0", "expiration_date": exp_str, "tradability": "tradable", "state": "active"}]
                    return {"instruments": inst, "results": inst}
                if tool == "get_option_quotes":
                    return {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": "cid-gm-55c",
                                    "bid_price": "2.10",
                                    "ask_price": "2.18",
                                    "mark_price": "2.14",
                                    "implied_volatility": "0.38",
                                    "delta": "0.50",
                                    "gamma": "0.06",
                                    "theta": "-0.05",
                                    "vega": "0.08",
                                    "open_interest": 4200,
                                    "volume": 350,
                                    "updated_at": now_iso,
                                }
                            }
                        ]
                    }
                return {}

            broker.call.side_effect = _fake_call
            broker.pages.return_value = [
                {"id": "cid-gm-55c", "symbol": "GM", "chain_symbol": "GM", "type": "call", "strike_price": "55.0", "expiration_date": exp_str, "trade_value_multiplier": "100.0", "tradability": "tradable", "state": "active"}
            ]
            worker = OptionsWorker(root, broker=broker)
            worker.ledger.set(
                "account",
                {
                    "account_number": "YOUR_RH_ACCOUNT_ID",
                    "equity": 3096.37,
                    "cash": 3096.37,
                    "buying_power": 3096.37,
                    "limited_margin": True,
                    "options_value": 0.0,
                    "option_positions": {},
                    "positions": {},
                    "quotes": {"GM": {"bid": 55.0, "ask": 55.02, "last_trade_price": 55.01}},
                },
            )
            worker.ledger.set("halt", {"at": now_iso, "reasons": ["day_pnl limit exceeded", "week_pnl limit exceeded"]})
            worker.ledger.set("risk_marks", {"day_start": 3194.53, "day_pnl": -98.16})
            worker.ledger.set("macro_regime", {"regime": "BULL_EXPANSION", "p_bull": 0.97, "p_bear": 0.02})
            # D1 negative check: unpromoted timestamp-free dossier MUST contribute 0.0 drift!
            worker.ledger.set("weekend_symbol_dossiers", {"symbols": {"GM": {"conviction": 0.65, "risk_veto": False}}})

            fake_pricer = MagicMock()
            fake_pricer.device = "cpu"
            fake_pricer.fit_iv_smile_manifold.return_value = {}
            fake_pricer.compute_cos_smile_edge.return_value = {}
            fake_pricer.condition_parameters.return_value = (0.045, 2.0, 0.0)
            captured_specs = []

            def _fake_batch(specs, **kwargs):
                captured_specs.extend(specs)
                return [
                    {
                        "mc_price": 2.30,
                        "lsm_price": 2.32,
                        "early_exercise_premium": 0.02,
                        "first_passage_tp_pop": 0.56,
                        "stop_out_prob": 0.25,
                        "optimal_tp_pct": 35.0,
                        "pathwise_ev_dollars": 14.5,
                        "gpu_snell_ev": 16.0,
                        "gpu_snell_opt_stop_prob": 0.54,
                        "phys_pop": 0.56,
                        "rn_mc_pop": 0.49,
                        "cvar_99": -55.0,
                        "stopped_cvar_99": -54.0,
                        "device": "cpu",
                    }
                    for _ in specs
                ]

            fake_pricer.price_contracts_batched.side_effect = _fake_batch
            worker._get_or_create_pricer = lambda: fake_pricer  # type: ignore[method-assign]

            with patch("trading_control.calendar.market_session", return_value={"open": False, "is_extended": False, "market_hours": "closed"}):
                health_unprom = worker.cycle()

            self.assertGreater(health_unprom["gpu_enriched"], 0)
            self.assertEqual(len(captured_specs), 1)
            mu_without_dossier = float(captured_specs[0]["mu_eff"])
            self.assertLessEqual(mu_without_dossier, 0.15, "D1: unpromoted timestamp-free dossier must yield 0.0 drift boost")

            # D1 positive check: promoted, fresh, non-expired dossier boosts mu_eff > 0.15!
            captured_specs.clear()
            exp_dossier_iso = (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat()
            worker.ledger.set(
                "weekend_symbol_dossiers",
                {
                    "symbols": {
                        "GM": {
                            "conviction": 0.65,
                            "uncertainty": 0.20,
                            "fresh_unpriced_catalyst": True,
                            "promoted": True,
                            "risk_veto": False,
                            "evidence_at": now_iso,
                            "expires_at": exp_dossier_iso,
                        }
                    }
                },
            )
            with patch("trading_control.calendar.market_session", return_value={"open": False, "is_extended": False, "market_hours": "closed"}):
                health = worker.cycle()

            self.assertGreater(health["gpu_enriched"], 0, "Halted OptionsWorker MUST still GPU-enrich budget-fit contracts!")
            self.assertEqual(len(captured_specs), 1)
            # Verify promoted fresh dossier + BULL_EXPANSION regime drift conditioned mu_eff > 0.15 (and strictly > baseline)!
            self.assertGreater(captured_specs[0]["mu_eff"], 0.15)
            self.assertGreater(captured_specs[0]["mu_eff"], mu_without_dossier)
            od = worker.ledger.get("option_discovery") or {}
            self.assertFalse(od.get("execution_eligible"), "Global halt coherence MUST still keep execution_eligible=False")
            cands = od.get("candidates") or []
            self.assertEqual(len(cands), 1)
            self.assertTrue(cands[0].get("position_budget_fit"))
            self.assertFalse(cands[0].get("execution_eligible"))
            self.assertGreater(float(cands[0].get("sim_mu_eff") or 0.0), 0.15)


if __name__ == "__main__":
    unittest.main()
