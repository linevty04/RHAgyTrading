"""Regression tests for Dec 2 empirical calibration, bug fixes, LoRA CI adapter, ABTP tweaks,
200 intraday options action limit, and confident larger-bet options configuration."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from trading_control.ci_foundation_engine import (
    RESIDUAL_ADAPTER_FEATURE_DIM,
    _save_mamba3_residual_adapter_atomic,
    _solve_residual_quantile_head,
    apply_mamba3_residual_adapter,
    load_mamba3_residual_adapter,
)
from trading_control.equity_sim_tracker import evaluate_held_equity_sim_vs_reality
from trading_control.option_sim_tracker import evaluate_held_option_sim_vs_reality
from trading_control.ledger import Ledger
from trading_control.pdt_and_settlement import PDTGovernor
from trading_control.risk import RiskManager
from trading_control.service import Controller
from trading_control.types import OrderIntent, validate_control_config

ROOT = Path(__file__).resolve().parents[1]


class TestDec2CalibrationLoraAbtpAnd200Limit(unittest.TestCase):
    def setUp(self) -> None:
        self.live_cfg = json.loads((ROOT / "trading_control" / "config.json").read_text(encoding="utf-8"))

    def test_01_stale_bull_catalyst_never_blocks_equity_doa_cut(self) -> None:
        """Reproduces live Dec 2 GM failure: stale entry bull NLP (>=0.60) MUST NOT block 25m/30m DOA cut."""
        entry_dt = datetime(2026, 12, 2, 18, 32, 17, tzinfo=timezone.utc)  # 13:32:17 ET
        now_dt = datetime(2026, 12, 2, 19, 2, 30, tzinfo=timezone.utc)    # 14:02:30 ET (30.2m RTH)
        anchor = {
            "entry_ts": entry_dt.isoformat(),
            "first_fill_ts": entry_dt.isoformat(),
            "entry_spot": 84.19,
            "entry_mu_eff": 0.14,
            "pre_tp_first_prob": 0.45,
        }
        ev = evaluate_held_equity_sim_vs_reality(
            symbol="GM",
            entry_cost=84.19,
            quantity=4.0,
            bid=83.18,       # -1.20%
            ask=83.20,
            stop_price=82.71,
            target_price=86.29,
            peak_price=84.19,  # MFE = 0.0%
            vol20=0.022,
            live_nlp_score=1.40,  # Stale bullish news score that previously blocked DOA!
            fp_drift=-0.015,
            l2_obi=-0.12,
            anchor=anchor,
            now_dt=now_dt,
            is_intraday_sniper=True,
            doa_minutes=25.0,
            doa_max_mfe_frac=0.0025,
            doa_loss_frac=-0.0065,
        )
        self.assertEqual(ev["recommended_action"], "sim_divergence_stop")
        self.assertIn("sniper_doa_30m_cut", ev["reason_detail"])

    def test_02_equity_abtp_peak_harvest_captures_mfe_even_with_bull_news(self) -> None:
        """Reproduces Dec 2 PLTR/CBRL MFE giveback: +1.05% MFE pulling back 0.30% harvests green profit."""
        entry_dt = datetime(2026, 12, 2, 18, 5, 0, tzinfo=timezone.utc)
        now_dt = datetime(2026, 12, 2, 18, 25, 0, tzinfo=timezone.utc)
        anchor = {
            "entry_ts": entry_dt.isoformat(),
            "first_fill_ts": entry_dt.isoformat(),
            "entry_spot": 73.07,
            "entry_mu_eff": 0.12,
            "pre_tp_first_prob": 0.48,
        }
        ev = evaluate_held_equity_sim_vs_reality(
            symbol="CBRL",
            entry_cost=73.07,
            quantity=4.0,
            bid=73.62,         # +0.75% live
            ask=73.64,
            stop_price=72.00,
            target_price=74.90,
            peak_price=73.86,  # +1.08% MFE, pullback = 0.325% >= 0.25%
            vol20=0.025,
            live_nlp_score=1.35,  # Bullish news must NOT block ABTP rollover harvest when velocity stalls
            fp_drift=-0.004,
            l2_obi=-0.08,
            anchor=anchor,
            now_dt=now_dt,
            is_intraday_sniper=True,
            abtp_min_mfe_frac=0.0085,
            abtp_pullback_frac=0.0025,
        )
        self.assertEqual(ev["recommended_action"], "sim_peak_harvest")
        self.assertIn("abtp_eq_peak_harvest", ev["reason_detail"])

    def test_03_lora_median_locked_adapter_preserves_rank_ic_and_roundtrips(self) -> None:
        """Median-locked LoRA + affine band-scale adapter zeroes W[4,:], preserves T0, and roundtrips cleanly."""
        rng = np.random.default_rng(7)
        n = 400
        z_tr = rng.normal(0.0, 1.0, size=(n, RESIDUAL_ADAPTER_FEATURE_DIM))
        z_q = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])
        med = rng.normal(0.0, 0.04, size=(n, 1))
        # Over-wide 2.0x raw bands
        u_tr = med + z_q[None, :] * 0.20
        y_tr = (med[:, 0] + rng.normal(0.0, 0.10, size=n))

        w_mat, b_vec, band_scale, alpha_med, backend = _solve_residual_quantile_head(
            z_tr, u_tr, y_tr, l2_reg=0.45, lora_rank=2, lock_median_weights=True, device="cpu",
        )
        self.assertEqual(w_mat.shape, (9, RESIDUAL_ADAPTER_FEATURE_DIM))
        self.assertEqual(band_scale.shape, (9,))
        self.assertAlmostEqual(alpha_med, 1.0, places=6)
        # Row 4 (q50 median) feature weights MUST be exactly zero -> zero Rank-IC distortion!
        np.testing.assert_allclose(w_mat[4, :], 0.0, atol=1e-12)
        # Over-wide tails must shrink (band_scale mean < 0.95)
        self.assertLess(float(np.mean(np.delete(band_scale, 4))), 0.95)
        self.assertIn("lora_r2", backend)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "quantile_residual_adapter.npz"
            _save_mamba3_residual_adapter_atomic(
                p,
                {
                    "intraday_2h": {
                        "W": w_mat,
                        "b": b_vec,
                        "feat_mean": np.zeros(RESIDUAL_ADAPTER_FEATURE_DIM),
                        "feat_scale": np.ones(RESIDUAL_ADAPTER_FEATURE_DIM),
                        "band_scale": band_scale,
                        "alpha_med": alpha_med,
                    }
                },
            )
            loaded = load_mamba3_residual_adapter(p)
            self.assertIsNotNone(loaded)
            np.testing.assert_allclose(loaded["horizons"]["intraday_2h"]["band_scale"], band_scale, rtol=1e-6)
            q_in = np.sort(100.0 * np.exp((0.02 + z_q * 0.20) / 10.0))
            q_t0 = apply_mamba3_residual_adapter(q_in, 100.0, "intraday_2h", loaded, template_id="T0")
            np.testing.assert_array_equal(q_t0, q_in)
            q_t4 = apply_mamba3_residual_adapter(q_in, 100.0, "intraday_2h", loaded, template_id="T4")
            self.assertTrue(np.all(np.diff(q_t4) >= -1e-12))
            # Outer 80% interval width strictly narrowed on over-wide input
            self.assertLess(float(q_t4[8] - q_t4[0]), float(q_in[8] - q_in[0]))

    def test_04_option_outlay_scaled_abtp_conviction_cap_and_doa_cut(self) -> None:
        """Verifies outlay-scaled ABTP on larger $600 bets, deep-giveback shield break, and 35m option DOA cut."""
        now_dt = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
        anchor = {
            "entry_ts": (now_dt - timedelta(minutes=40)).isoformat(),
            "first_fill_ts": (now_dt - timedelta(minutes=40)).isoformat(),
            "entry_spot": 100.0,
            "entry_iv": 0.45,
            "entry_delta": 0.50,
            "entry_mu_eff": 0.12,
            "pre_gpu_mc_pop": 0.52,
        }
        # (a) Large $600 bet (prem=$3.00, qty=2): tiny +$22 (+3.6%) HWM spike is noise (8% * $600 = $48 floor!) -> HOLD!
        ev_noise = evaluate_held_option_sim_vs_reality(
            contract_id="cid-large-noise",
            symbol="NVDA",
            option_type="call",
            strike=100.0,
            dte_days=18.0,
            entry_premium=3.00,
            quantity=2,
            bid=3.05,          # +1.67% (+$10), below 4%*$600=$24 green floor
            ask=3.09,
            spot=100.25,
            iv=0.45,
            delta=0.50,
            peak_mark=3.11,    # +3.67% (+$22), below 8%*$600=$48 HWM floor
            anchor=anchor,
            now_dt=now_dt,
            mins_since_open=180.0,
            is_overnight_exempt=False,
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
        )
        self.assertNotEqual(ev_noise["recommended_action"], "sim_peak_harvest")

        # (b) 35m+ Option DOA cut: never went +3%, now -11.5% bid, negative continuation edge -> sim_divergence_stop!
        ev_doa = evaluate_held_option_sim_vs_reality(
            contract_id="cid-opt-doa",
            symbol="UBER",
            option_type="call",
            strike=70.0,
            dte_days=18.0,
            entry_premium=2.00,
            quantity=2,
            bid=1.77,         # -11.5%
            ask=1.81,         # mid 1.79 (-10.5%)
            spot=69.10,
            iv=0.42,
            delta=0.45,
            peak_mark=2.02,   # +1.0% < 3.0%
            anchor=anchor,
            gpu_research={
                "spot": 69.10,
                "gpu_ref_spot": 69.10,
                "gpu_ref_bid": 1.77,
                "gpu_ref_ask": 1.81,
                "gpu_mc_price": 1.74,
                "gpu_mc_pop": 0.34,
                "gpu_pathwise_ev": -4.0,
                "gpu_stopped_cvar99": -60.0,
            },
            now_dt=now_dt,
            mins_since_open=180.0,
            is_overnight_exempt=False,
            live_nlp_score=1.20,  # Stale bullish conviction MUST NOT block 35m DOA cut!
        )
        self.assertEqual(ev_doa["recommended_action"], "sim_divergence_stop")
        self.assertIn("option_doa_35m_cut", ev_doa["reason_detail"])

    def test_05_live_config_200_limit_and_confident_larger_options_within_hard_floor(self) -> None:
        """Validates live config.json: 200/208 token budget, Operation Fast & Hard full-cash option sizing
        (40/50/65%, 50 cts, $0 floor), and verifies RiskManager honors Apex cap & hard cash floor when set."""
        validate_control_config(self.live_cfg, require_core_keys=True)
        self.assertEqual(int(self.live_cfg["pdt_discretionary_tokens"]), 200)
        self.assertEqual(int(self.live_cfg["pdt_hard_limit_tokens"]), 208)
        self.assertAlmostEqual(float(self.live_cfg["option_risk_base_fraction"]), 0.40, places=4)
        self.assertAlmostEqual(float(self.live_cfg["option_risk_max_fraction"]), 0.50, places=4)
        self.assertAlmostEqual(float(self.live_cfg["apex_option_risk_max_fraction"]), 0.65, places=4)
        self.assertEqual(int(self.live_cfg["cvar_kelly_max_contracts"]), 50)
        self.assertAlmostEqual(float(self.live_cfg["sniper_min_pop"]), 0.380, places=4)
        self.assertAlmostEqual(float(self.live_cfg["sniper_min_pathwise_ev_usd"]), 1.50, places=4)
        self.assertAlmostEqual(float(self.live_cfg["sniper_maker_max_spread_pct"]), 0.050, places=4)
        # Operation Fast & Hard post-withdrawal ceilings ($0 floor, 98% options pool, 100% aggregate risk)
        self.assertAlmostEqual(float(self.live_cfg["hard_cash_floor_usd"]), 0.0, places=2)
        self.assertAlmostEqual(float(self.live_cfg["hard_options_loss_ceiling"]), 0.98, places=4)
        self.assertAlmostEqual(float(self.live_cfg["hard_aggregate_risk_ceiling"]), 1.0, places=4)

        # PDTGovernor default without explicit keys also defaults to 200 / 208 in Rule 4210 mode
        gov_def = PDTGovernor(config={"finra_4210_mode": "intraday_margin_2026"}, db_path=None)
        self.assertEqual(gov_def.discretionary_token_limit, 200)
        self.assertEqual(gov_def.emergency_token_limit, 208)

        # RiskManager honors configured Apex option cap & hard cash floor (no hardcoded 0.14 clip!)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_floor_chk = {
                **self.live_cfg,
                "hard_cash_floor_usd": 1000.0,
                "hard_cash_floor_nav_fraction": 0.30,
                "apex_option_risk_max_fraction": 0.24,
                "option_risk_base_fraction": 0.14,
                "option_risk_max_fraction": 0.20,
            }
            rm = RiskManager(cfg_floor_chk, Ledger(Path(tmp) / "control.db"))
            acct_apex = {
                "equity": 3100.0,
                "cash": 2600.0,
                "buying_power": 2600.0,
                "is_apex_aligned": True,
                "apex_option_risk_fraction": 0.24,
                "dynamic_option_risk_fraction": 0.20,
                "dynamic_options_loss_fraction": 0.65,
                "dynamic_aggregate_risk_fraction": 0.70,
            }
            lims = rm.get_effective_limits(acct_apex, asset="option", model_status="production")
            self.assertAlmostEqual(lims["per_trade_risk_fraction"], 0.24, places=4)
            self.assertAlmostEqual(lims["per_trade_risk_usd"], 744.0, places=2)
            self.assertAlmostEqual(lims["effective_hard_cash_floor_usd"], 1000.0, places=2)

            # Attempted override above configured cap / hard ceiling is clipped strictly to 0.24
            acct_over = {**acct_apex, "apex_option_risk_fraction": 0.90}
            lims_over = rm.get_effective_limits(acct_over, asset="option", model_status="production")
            self.assertAlmostEqual(lims_over["per_trade_risk_fraction"], 0.24, places=4)

    def test_06_equity_composite_score_rewards_r20_and_ci_knowledge_synergy(self) -> None:
        """Verifies empirical r20 trend and 55/45 CI-Proto + Knowledge synergy uplift in equity composite scoring."""
        ctrl = object.__new__(Controller)
        ctrl.config = dict(self.live_cfg)
        q = {"bid": 50.25, "ask": 50.27, "previous_close": 49.50, "last_trade_price": 50.26}
        ci_bull = {
            "q50": 51.10, "continuation_prob": 0.64, "analog_win_rate": 0.60,
            "brier_skill": 0.04, "directional_weight": 0.45, "effective_weight": 0.45,
        }
        ci_bear = {
            "q50": 49.40, "continuation_prob": 0.36, "analog_win_rate": 0.40,
            "brier_skill": 0.04, "directional_weight": 0.45, "effective_weight": 0.45,
        }
        sc_high_r20, _ = ctrl.compute_intraday_equity_max_profit_score(
            "TEST", 0.76, [0.02, 0.12, 0.022], q, physics={"fokker_planck_pinn_drift": 0.02, "ci_proto": ci_bull},
            net_nlp=0.75, market_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        sc_neg_r20, _ = ctrl.compute_intraday_equity_max_profit_score(
            "TEST", 0.76, [0.02, -0.10, 0.022], q, physics={"fokker_planck_pinn_drift": 0.02, "ci_proto": ci_bull},
            net_nlp=0.75, market_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        sc_conflict, _ = ctrl.compute_intraday_equity_max_profit_score(
            "TEST", 0.76, [0.02, 0.12, 0.022], q, physics={"fokker_planck_pinn_drift": 0.02, "ci_proto": ci_bear},
            net_nlp=0.75, market_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        self.assertGreater(sc_high_r20, sc_neg_r20)
        self.assertGreater(sc_high_r20, sc_conflict)

    def test_07_offhours_handover_wick_and_thin_overnight_mid_guard(self) -> None:
        """Reproduces Dec 2 20:00:33 ET RKT handover wick ($15.37 x $15.54, mid $15.455 vs stop $15.37):
        - Blocked during 20:00-20:05 ET venue handover AND blocked on thin all_day_hours spread (>0.5%) when mid > stop.
        - True break (mid <= stop) outside handover OR catastrophic crash gap still executes immediately!"""
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {**self.live_cfg, "equity_unwind_mode": "disabled"}
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            broker = MagicMock()
            broker.schemas = {}
            ctrl = Controller(root, broker=broker)
            ctrl.executor = MagicMock()
            ctrl.executor.submit.return_value = {"state": "confirmed", "order_id": "ord-rkt-test"}

            def _run_case(obs_ts: str, bid: float, ask: float, market_hours: str = "all_day_hours") -> list:
                ctrl.ledger.set("intraday_sniper_equities", {
                    "RKT": {"symbol": "RKT", "entry_price": 15.675, "stop_price": 15.37, "target_price": 16.07},
                })
                ctrl.ledger.set("protection", {
                    "RKT": {
                        "position_id": f"pos-{obs_ts}-{bid}",
                        "high": 15.73,
                        "stop": 15.37,
                        "target": 16.07,
                        "trail_fraction": 0.0225,
                        "is_intraday_sniper": True,
                    }
                })
                q = {
                    "symbol": "RKT", "bid": bid, "ask": ask, "last": 0.5 * (bid + ask),
                    "observed_at": obs_ts, "received_at": obs_ts, "source": "robinhood", "synthetic": False,
                }
                ctrl.quotes = MagicMock(return_value={"RKT": q})
                acct = {
                    "equity": 3090.0, "cash": 2760.0, "buying_power": 2760.0, "observed_at": obs_ts,
                    "positions": {"RKT": {"symbol": "RKT", "quantity": 21.0, "sellable": 21.0, "average_cost": 15.675, "is_intraday_sniper": True}},
                    "quotes": {"RKT": q}, "orders": [],
                }
                sess = {"open": True, "session": "2026-12-03", "market_hours": market_hours, "is_extended": True, "observed_at": obs_ts}
                # Monkeypatch quote age check to accept deterministic past obs_ts cleanly
                import trading_control.service as svc_mod
                orig_vq = svc_mod.validate_quote
                svc_mod.validate_quote = lambda *a, **kw: None
                try:
                    return ctrl.monitor_protection(acct, session=sess)
                finally:
                    svc_mod.validate_quote = orig_vq

            # (a) 20:00:31 ET handover thin wick ($15.37 x $15.54, mid $15.455) -> BLOCKED (no false liquidation!)
            props_handover = _run_case("2026-12-03T01:00:31+00:00", 15.37, 15.54)
            self.assertEqual(len(props_handover), 0, f"Expected handover wick guard to hold, got {props_handover}")

            # (b) 20:15:00 ET outside handover, still thin 1.1% overnight spread ($15.37 x $15.54, mid $15.455 > $15.37) -> BLOCKED!
            props_thin_mid = _run_case("2026-12-03T01:15:00+00:00", 15.37, 15.54)
            self.assertEqual(len(props_thin_mid), 0, f"Expected thin overnight midpoint guard to hold, got {props_thin_mid}")

            # (c) 20:15:00 ET genuine break where midpoint ALSO breaches stop ($15.25 x $15.40, mid $15.325 <= $15.37) -> EXECUTES!
            props_true_break = _run_case("2026-12-03T01:15:00+00:00", 15.25, 15.40)
            self.assertEqual(len(props_true_break), 1, f"Expected genuine break to execute stop, got {props_true_break}")

            # (d) 20:00:31 ET catastrophic crash gap ($14.50 x $14.60, < 0.945 * $15.675) -> BYPASSES handover & EXECUTES!
            props_crash = _run_case("2026-12-03T01:00:31+00:00", 14.50, 14.60)
            self.assertEqual(len(props_crash), 1, f"Expected catastrophic crash gap to bypass handover guard, got {props_crash}")

    def test_08_abtp_eq_peak_harvest_floor_allows_030_pct_exit(self) -> None:
        """Verifies service.py permits abtp_eq_peak_harvest execution at +0.75% live profit (below legacy 1.2% floor)."""
        from unittest.mock import MagicMock, patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {**self.live_cfg, "equity_unwind_mode": "disabled", "high_score_equity_step_runner_enabled": False}
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            broker = MagicMock()
            broker.schemas = {}
            ctrl = Controller(root, broker=broker)
            ctrl.executor = MagicMock()
            ctrl.executor.submit.return_value = {"state": "confirmed", "order_id": "ord-cbrl-abtp"}
            ctrl.ledger.set("intraday_sniper_equities", {
                "CBRL": {"symbol": "CBRL", "entry_price": 73.07, "stop_price": 72.00, "target_price": 74.90},
            })
            ctrl.ledger.set("protection", {
                "CBRL": {
                    "position_id": "pos-cbrl-abtp",
                    "high": 73.86,   # +1.08% MFE
                    "stop": 73.22,
                    "target": 74.90,
                    "trail_fraction": 0.0055,
                    "is_intraday_sniper": True,
                }
            })
            obs_ts = "2026-12-02T18:25:00+00:00"
            q = {
                "symbol": "CBRL", "bid": 73.66, "ask": 73.68, "last": 73.67,  # +0.81% live (above $73.62 trail stop, below 1.2% legacy floor!)
                "observed_at": obs_ts, "received_at": obs_ts, "source": "robinhood", "synthetic": False,
            }
            ctrl.quotes = MagicMock(return_value={"CBRL": q})
            acct = {
                "equity": 3090.0, "cash": 2760.0, "buying_power": 2760.0, "observed_at": obs_ts,
                "positions": {"CBRL": {"symbol": "CBRL", "quantity": 4.0, "sellable": 4.0, "average_cost": 73.07, "is_intraday_sniper": True, "enable_sim_vs_reality": True}},
                "quotes": {"CBRL": q}, "orders": [],
            }
            sess = {"open": True, "session": "2026-12-02", "market_hours": "regular_hours", "is_extended": False, "observed_at": obs_ts}
            fake_eval = {
                "recommended_action": "sim_peak_harvest",
                "reason_detail": "abtp_eq_peak_harvest(mfe=+1.08%,pnl=+0.75%,pb=0.32%,vel=-0.40/h)",
                "gittins_bps_per_hr": -1.5,
                "protect_from_recirc_trim": False,
            }
            import trading_control.service as svc_mod
            orig_vq = svc_mod.validate_quote
            svc_mod.validate_quote = lambda *a, **kw: None
            try:
                with patch("trading_control.equity_sim_tracker.evaluate_held_equity_sim_vs_reality", return_value=fake_eval):
                    props = ctrl.monitor_protection(acct, session=sess)
            finally:
                svc_mod.validate_quote = orig_vq
            self.assertEqual(len(props), 1, f"Expected abtp_eq_peak_harvest to execute at +0.75%, got {props}")
            self.assertEqual(props[0]["reason"], "sim_peak_harvest")

    def test_09_research_service_5m_rth_aggregation_fallback_on_interpolated_day_bar(self) -> None:
        """Bug #1 regression: when Robinhood serves `interpolated=True, volume=0` on `interval='day'` after 16:20 ET,
        ResearchService synthesizes the settled daily OHLCV bar from complete settled 5m RTH candles (`>= 60` bars),
        and refuses to fabricate a daily bar from an incomplete partial intraday session."""
        from datetime import datetime, timedelta, timezone
        from unittest.mock import MagicMock
        from trading_control.discovery_store import DiscoveryStore
        from trading_control.research_service import ResearchService

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database" / "observed").mkdir(parents=True, exist_ok=True)
            (root / "database" / "research").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {**self.live_cfg, "symbols": ["SPY", "QQQ"], "options_core_universe": []}
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            DiscoveryStore(root / "database" / "discovery.db")

            # Build 220 prior daily bars ending 2026-12-01 + interpolated volume=0 bar for 2026-12-02
            hist_days = []
            cur = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
            while len(hist_days) < 220:
                if cur.weekday() < 5:
                    hist_days.append(cur.strftime("%Y-%m-%dT00:00:00Z"))
                cur -= timedelta(days=1)
            hist_days.reverse()

            def _day_bars(base_px: float):
                import math as _m
                out = []
                for i, ts in enumerate(hist_days):
                    px = base_px + i * 0.10 + 12.0 * _m.sin(i / 5.0)
                    out.append({
                        "begins_at": ts, "open_price": f"{px - 0.15:.2f}",
                        "high_price": f"{px + 1.50:.2f}", "low_price": f"{px - 1.50:.2f}",
                        "close_price": f"{px:.2f}", "volume": 10000000, "interpolated": False,
                    })
                # Dec 2 still interpolated=True, volume=0 on interval='day'
                out.append({
                    "begins_at": "2026-12-02T00:00:00Z", "open_price": f"{base_px:.2f}",
                    "high_price": f"{base_px:.2f}", "low_price": f"{base_px:.2f}",
                    "close_price": f"{base_px:.2f}", "volume": 0, "interpolated": True,
                })
                return out

            # Complete 78-bar 5m RTH session for SPY (14:30Z..20:55Z), incomplete 20-bar session for QQQ
            spy_5m = [
                {
                    "begins_at": (datetime(2026, 12, 2, 14, 30, tzinfo=timezone.utc) + timedelta(minutes=5 * k)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "open_price": f"{737.91 if k == 0 else 738.00:.2f}",
                    "high_price": f"{741.32 if k == 10 else 739.50:.2f}",
                    "low_price": f"{736.75 if k == 20 else 737.50:.2f}",
                    "close_price": f"{738.82 if k == 77 else 738.50:.2f}",
                    "volume": 150000, "interpolated": False,
                }
                for k in range(78)
            ]
            qqq_5m_partial = spy_5m[:20]  # Incomplete (<60 bars, ends 11:05 ET) -> MUST be rejected!

            broker = MagicMock()
            broker.schemas = {}
            def _fake_call(tool, params):
                if tool == "get_equity_historicals":
                    if params.get("interval") == "day":
                        return {"results": [
                            {"symbol": s, "bars": _day_bars(700.0 if s == "SPY" else 650.0)}
                            for s in params["symbols"]
                        ]}
                    if params.get("interval") == "5minute":
                        return {"results": [
                            {"symbol": s, "bars": spy_5m if s == "SPY" else qqq_5m_partial}
                            for s in params["symbols"]
                        ]}
                return {}
            broker.call.side_effect = _fake_call

            rs = ResearchService(root, broker=broker)
            # Run at 22:30 ET on 2026-12-02 (2026-12-03T03:30:00Z, well after 16:20 ET settle cutoff)
            rs.cycle(now=datetime(2026, 12, 3, 3, 30, tzinfo=timezone.utc))
            wm = rs.ledger.get("bar_watermarks", {})
            self.assertEqual(str(wm.get("SPY"))[:10], "2026-12-02")
            self.assertEqual(str(wm.get("QQQ"))[:10], "2026-12-01")  # Incomplete 5m rejected!
            with DiscoveryStore(root / "database" / "discovery.db", readonly=True).connect() as dc:
                row_spy = dc.execute("SELECT open, high, low, close, volume FROM bars WHERE symbol='SPY' AND substr(as_of,1,10)='2026-12-02'").fetchone()
            self.assertIsNotNone(row_spy)
            self.assertAlmostEqual(float(row_spy["open"]), 737.91, places=2)
            self.assertAlmostEqual(float(row_spy["high"]), 741.32, places=2)
            self.assertAlmostEqual(float(row_spy["low"]), 736.75, places=2)
            self.assertAlmostEqual(float(row_spy["close"]), 738.82, places=2)

    def test_10_ci_grade_matured_forecasts_no_limit800_starvation_and_disc_db_lookup(self) -> None:
        """Bug #2 regression: 900+ unresolvable recent intraday rows MUST NOT starve older daily_5d rows
        or >48h expired intraday rows, and `disc_db_path` daily bars resolve daily_5d symbols omitted from caller."""
        from datetime import datetime, timezone
        import sqlite3
        from trading_control.ci_foundation_engine import (
            CI_HORIZON_CONTRACT_VERSION,
            ensure_ci_tables,
            grade_matured_forecasts,
        )
        from trading_control.discovery_store import DiscoveryStore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_db = root / "trading_memory.db"
            disc_db = root / "discovery.db"
            ensure_ci_tables(mem_db)
            dstore = DiscoveryStore(disc_db)
            dstore.upsert_bars([
                {
                    "symbol": "STARVED", "as_of": "2026-12-02T00:00:00Z",
                    "received_at": "2026-12-02T21:10:00+00:00",
                    "open": 100.0, "high": 103.0, "low": 99.0, "close": 102.5, "volume": 5000000,
                }
            ])
            q9 = json.dumps([95.0, 97.0, 98.5, 99.5, 101.0, 102.0, 103.5, 105.0, 107.0])
            from contextlib import closing
            with closing(sqlite3.connect(str(mem_db))) as conn:
                # 850 recent unresolvable intraday pending rows (would starve everything under DESC LIMIT 800!)
                rows_ins = []
                for k in range(850):
                    rows_ins.append((
                        f"ROTSYM{k}:intraday_1h:20261202T1900", f"ROTSYM{k}", "intraday_1h", 12, 300,
                        "2026-12-02T18:00:00+00:00", "2026-12-02T19:00:00+00:00", "T4", 100.0,
                        q9, q9, "{}", None, None, None, None, None, "pending", "2026-12-02",
                        "sha_test", "rev_test", "mamba3_cuda", q9, CI_HORIZON_CONTRACT_VERSION,
                    ))
                # 1 overdue daily_5d row (5 trading days: Nov 24 -> Dec 2, skipping Nov 26 Thanksgiving!)
                rows_ins.append((
                    "STARVED:daily_5d:20261124", "STARVED", "daily_5d", 5, 86400,
                    "2026-11-24T16:00:00+00:00", "2026-12-02T21:00:00+00:00", "T4", 100.0,
                    q9, q9, "{}", None, None, None, None, None, "pending", "2026-12-02",
                    "sha_test", "rev_test", "mamba3_cuda", q9, CI_HORIZON_CONTRACT_VERSION,
                ))
                # 1 old >48h overdue RTH weekday intraday row (Wed Nov 25 10:00->11:00 ET) eligible for expiration
                rows_ins.append((
                    "OLDROT:intraday_1h:20261125T1600", "OLDROT", "intraday_1h", 12, 300,
                    "2026-11-25T15:00:00+00:00", "2026-11-25T16:00:00+00:00", "T4", 100.0,
                    q9, q9, "{}", None, None, None, None, None, "pending", "2026-11-25",
                    "sha_test", "rev_test", "mamba3_cuda", q9, CI_HORIZON_CONTRACT_VERSION,
                ))
                conn.executemany(
                    """
                    INSERT INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                        realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80,
                        outcome_status, target_session_date,
                        checkpoint_sha256, artifact_revision, backend_used, t0_quantiles_json,
                        horizon_contract_version
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    rows_ins,
                )
                conn.commit()

            res = grade_matured_forecasts(
                mem_db_path=mem_db,
                disc_db_path=disc_db,
                daily_bars={},      # Caller omits STARVED -> MUST load from disc_db_path!
                intraday_bars={},
                now_utc=datetime(2026, 12, 3, 3, 30, tzinfo=timezone.utc),
                enforce_rth_intraday=True,
            )
            self.assertEqual(res["scored"], 1, f"Expected STARVED daily_5d scored via disc_db_path, got {res}")
            self.assertGreaterEqual(res["expired"], 1, f"Expected >48h OLDROT intraday expired, got {res}")

    def test_11_catalyst_kind_weights_suppress_hype_and_amplify_verified_alpha(self) -> None:
        """Bug #3a regression: hype spam (`momentum_hype`, `growth_catalyst`, `sec_6-K`) is heavily downweighted
        and blocked from synergy inflation, while verified alpha (`analyst`, `capital`, `federal_award_match`) is amplified."""
        import sqlite3
        from datetime import datetime, timedelta, timezone
        from trading_control.discovery_store import DiscoveryStore, catalyst_kind_weight

        self.assertLessEqual(catalyst_kind_weight("momentum_hype"), 0.25)
        self.assertLessEqual(catalyst_kind_weight("growth_catalyst"), 0.25)
        self.assertLessEqual(catalyst_kind_weight("sec_6-K"), 0.30)
        self.assertGreaterEqual(catalyst_kind_weight("analyst"), 1.20)
        self.assertGreaterEqual(catalyst_kind_weight("capital"), 1.20)
        self.assertGreaterEqual(catalyst_kind_weight("federal_award_match"), 1.20)
        self.assertEqual(catalyst_kind_weight("unknown_custom_test_kind"), 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(json.dumps(self.live_cfg), encoding="utf-8")
            dstore = DiscoveryStore(root / "database" / "discovery.db")
            now_dt_t = datetime.now(timezone.utc)
            now_iso = now_dt_t.isoformat()
            exp_iso = (now_dt_t + timedelta(days=2)).isoformat()
            with dstore.connect() as conn:
                conn.execute(
                    "INSERT INTO catalysts(id, symbol, kind, direction, score, observed_at, expires_at, payload) VALUES (?,?,?,?,?,?,?,?)",
                    ("c1", "HYPE", "momentum_hype", 0.50, 0.80, now_iso, exp_iso, json.dumps({"title": "Stock surges on momentum"})),
                )
                conn.execute(
                    "INSERT INTO catalysts(id, symbol, kind, direction, score, observed_at, expires_at, payload) VALUES (?,?,?,?,?,?,?,?)",
                    ("c2", "HYPE", "growth_catalyst", 0.50, 0.80, now_iso, exp_iso, json.dumps({"title": "Company unveils new platform"})),
                )
                conn.execute(
                    "INSERT INTO catalysts(id, symbol, kind, direction, score, observed_at, expires_at, payload) VALUES (?,?,?,?,?,?,?,?)",
                    ("c3", "REAL", "analyst", 0.50, 0.80, now_iso, exp_iso, json.dumps({"title": "Goldman upgrades target"})),
                )
                conn.execute(
                    "INSERT INTO catalysts(id, symbol, kind, direction, score, observed_at, expires_at, payload) VALUES (?,?,?,?,?,?,?,?)",
                    ("c4", "REAL", "federal_award_match", 0.50, 0.80, now_iso, exp_iso, json.dumps({"title": "DoD awards $500M contract"})),
                )
            ctrl = object.__new__(Controller)
            ctrl.root = root
            ctrl.config = dict(self.live_cfg)
            ctrl.ledger = None
            hype_sc, _ = ctrl.catalyst_score("HYPE")
            real_sc, _ = ctrl.catalyst_score("REAL")
            self.assertLess(hype_sc, 0.25, f"Hype spam should be suppressed (<0.25), got {hype_sc}")
            self.assertGreater(real_sc, 1.00, f"Verified analyst+award triad should exceed 1.0, got {real_sc}")
            self.assertGreater(real_sc, hype_sc * 4.0)

    def test_12_equity_sim_calibration_r20_r5_tp_prob_upgrade(self) -> None:
        """Bug #3b regression: fit_equity_sim_calibration includes r20, r5, tp_first_prob with non-negative nlp_score
        and predict_calibrated_equity_return stays backwards-compatible while rewarding strong r20/tp_first_prob."""
        import sqlite3
        from trading_control.equity_sim_tracker import (
            ensure_equity_sim_tables,
            fit_equity_sim_calibration,
            predict_calibrated_equity_return,
        )

        from contextlib import closing
        with tempfile.TemporaryDirectory() as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            with closing(sqlite3.connect(str(mem_db))) as conn:
                ensure_equity_sim_tables(conn)
                for i in range(40):
                    r20_v = 0.15 if (i % 2 == 0) else -0.10
                    r5_v = 0.05 if (i % 2 == 0) else -0.04
                    tp_p = 0.62 if (i % 2 == 0) else 0.38
                    ret_pct = 2.4 if (i % 2 == 0) else -1.1
                    pnl = 6.0 if (i % 2 == 0) else -2.75
                    conn.execute(
                        """
                        INSERT INTO equity_sim_anchors (
                            anchor_id, symbol, entry_ts, exit_ts, status, entry_posterior,
                            pre_mc_mean_ret, pre_snell_opt_ret, entry_nlp_score, entry_spread_frac,
                            entry_vol20, entry_r20, entry_r5, pre_tp_first_prob, realized_return_pct, realized_pnl
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            f"a{i}", "TEST", f"2026-11-{(i%20)+1:02d}T15:00:00+00:00",
                            f"2026-11-{(i%20)+1:02d}T18:00:00+00:00", "closed", 0.70,
                            0.015, 0.025, 0.30, 0.001, 0.025, r20_v, r5_v, tp_p, ret_pct, pnl,
                        ),
                    )
                conn.commit()
            cal = fit_equity_sim_calibration(mem_db)
            w = cal["weights"]
            self.assertIn("r20", w)
            self.assertIn("r5", w)
            self.assertIn("tp_first_prob_centered", w)
            self.assertGreater(w["r20"], 0.01)
            self.assertGreaterEqual(w["nlp_score"], 0.0)
            hi = predict_calibrated_equity_return(cal, posterior=0.72, r20=0.18, r5=0.06, tp_first_prob=0.62)
            lo = predict_calibrated_equity_return(cal, posterior=0.72, r20=-0.12, r5=-0.05, tp_first_prob=0.38)
            compat = predict_calibrated_equity_return(cal, posterior=0.72)  # legacy signature works
            self.assertGreater(hi, lo)
            self.assertGreater(compat, 0.0)

    def test_13_option_effective_stopping_ev_snell_honest_calibration(self) -> None:
        """Bug #4 regression: compute_effective_stopping_ev + predict_calibrated_option_ev + eval_option_eligibility
        qualify genuine positive-Snell setups under post-QC honest phys_pop (e.g. HOOD/UBER) while strictly rejecting
        zero-edge martingales and negative-Snell mirages."""
        from trading_control.option_sim_tracker import (
            SNIPER_SIM_PRIOR_WEIGHTS,
            compute_effective_stopping_ev,
            predict_calibrated_option_ev,
        )
        from trading_control.options_worker import eval_option_eligibility

        self.assertEqual(SNIPER_SIM_PRIOR_WEIGHTS, (0.0, 0.00, 0.10, 0.90, 0.00))
        self.assertAlmostEqual(compute_effective_stopping_ev(-0.41, 5.56), 3.47, places=2)
        self.assertAlmostEqual(compute_effective_stopping_ev(2.50, None), 2.50, places=2)

        cal_prior = {"sniper_mode": True, "prior_fallback": True, "fit_sample_count": 0, "weights": {
            "intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.10, "gpu_pathwise_ev": 0.90, "spread_usd": 0.0,
        }}
        base_cand = {
            "symbol": "UBER", "type": "call", "strike": 67.0, "dte_days": 16.0, "expiration_date": "2026-12-18",
            "spot": 66.15, "bid": 1.63, "ask": 1.68, "maker_entry_price": 1.64, "spread_fraction": 0.030, "iv": 0.363,
            "greeks": {"delta": 0.45, "gamma": 0.05, "theta": -0.05, "iv": 0.363},
            "gpu_mc_price": 1.658, "gpu_mc_pop": 0.418, "gpu_mc_ev": 0.50,
            "gpu_pathwise_ev": -0.41, "gpu_snell_ev": 5.56,
            "sim_mu_eff": 0.162, "liquidity_qualified": True,
        }
        from datetime import date as _d_test
        ev_uber = predict_calibrated_option_ev(base_cand, cal_prior, live_bid=1.63, live_ask=1.64, sniper_mode=True)
        self.assertGreater(ev_uber, 3.0)

        elig_uber = eval_option_eligibility(
            dict(base_cand), "UBER", sniper_mode=True, sniper_cfg=self.live_cfg,
            opt_cal=cal_prior, predict_calibrated_option_ev=predict_calibrated_option_ev,
            research_bp=2000.0, real_liq=3000.0, eff_padding=1000.0,
            max_candidate_budget=600.0, std_candidate_budget=600.0, hard_liq_cap=1500.0,
            today_date=_d_test(2026, 12, 2),
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        self.assertTrue(elig_uber, "Genuine +$5.56 Snell UBER $67C should qualify at post-QC honest pop=0.418")

        # Zero-edge martingale (pop=0.393, pw=-1.79, snell=-1.50) MUST be rejected!
        zero_cand = {**base_cand, "gpu_mc_pop": 0.393, "gpu_pathwise_ev": -1.79, "gpu_snell_ev": -1.50}
        elig_zero = eval_option_eligibility(
            zero_cand, "UBER", sniper_mode=True, sniper_cfg=self.live_cfg,
            opt_cal=cal_prior, predict_calibrated_option_ev=predict_calibrated_option_ev,
            research_bp=2000.0, real_liq=3000.0, eff_padding=1000.0,
            max_candidate_budget=600.0, std_candidate_budget=600.0, hard_liq_cap=1500.0,
            today_date=_d_test(2026, 12, 2),
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        self.assertFalse(elig_zero, "Zero-edge negative-Snell candidate MUST be rejected")

        # High-pop negative-Snell mirage (pop=0.44, pw=+3.0, snell=-0.50) MUST be rejected!
        neg_snell = {**base_cand, "gpu_mc_pop": 0.44, "gpu_pathwise_ev": 3.0, "gpu_snell_ev": -0.50}
        elig_neg = eval_option_eligibility(
            neg_snell, "UBER", sniper_mode=True, sniper_cfg=self.live_cfg,
            opt_cal=cal_prior, predict_calibrated_option_ev=predict_calibrated_option_ev,
            research_bp=2000.0, real_liq=3000.0, eff_padding=1000.0,
            max_candidate_budget=600.0, std_candidate_budget=600.0, hard_liq_cap=1500.0,
            today_date=_d_test(2026, 12, 2),
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        self.assertFalse(elig_neg, "Negative-Snell mirage MUST be rejected even when pw=+3.0")

    def test_14_option_ci_rank_anti_contradiction_blocks_hood_style_bearish_call(self) -> None:
        """Goal upgrade #3: blocks CALLS when ci-proto ci_rank_score <= -0.35 (e.g. HOOD ci_rk=-1.468)
        and PUTS when ci_rank_score >= +0.35, unless extreme verified catalyst (|NLP| >= 0.90)."""
        from datetime import date as _d_test
        from trading_control.option_sim_tracker import predict_calibrated_option_ev
        from trading_control.options_worker import eval_option_eligibility

        cal_prior = {"sniper_mode": True, "prior_fallback": True, "fit_sample_count": 0, "weights": {
            "intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.10, "gpu_pathwise_ev": 0.90, "spread_usd": 0.0,
        }}
        hood_call = {
            "symbol": "HOOD", "type": "call", "strike": 72.0, "dte_days": 16.0, "expiration_date": "2026-12-18",
            "spot": 70.0, "bid": 6.05, "ask": 6.25, "maker_entry_price": 6.15, "spread_fraction": 0.032, "iv": 0.67,
            "greeks": {"delta": 0.52, "gamma": 0.03, "theta": -0.09, "iv": 0.67},
            "gpu_mc_price": 6.22, "gpu_mc_pop": 0.426, "gpu_mc_ev": 2.0,
            "gpu_pathwise_ev": -0.34, "gpu_snell_ev": 20.16, "ci_rank_score": -1.468,
            "sim_mu_eff": 0.221, "liquidity_qualified": True,
        }
        # Opposing bearish ci_rank_score (-1.468) with moderate catalyst -> BLOCKED (and clears stale cached sniper_qualified!)
        res_block = {**hood_call, "sniper_qualified": True}
        ok_block = eval_option_eligibility(
            res_block, "HOOD", cat_net=0.20, sniper_mode=True, sniper_cfg=self.live_cfg,
            opt_cal=cal_prior, predict_calibrated_option_ev=predict_calibrated_option_ev,
            research_bp=2000.0, real_liq=3000.0, eff_padding=1000.0,
            max_candidate_budget=750.0, std_candidate_budget=750.0, hard_liq_cap=1500.0,
            today_date=_d_test(2026, 12, 2), macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        self.assertFalse(ok_block)
        self.assertIs(res_block.get("sniper_qualified"), False)
        self.assertEqual(res_block.get("rejection_reason"), "opposing_ci_rank_direction")

        # Aligned bullish ci_rank_score (+0.30) -> QUALIFIES and clears any stale cached rejection_reason!
        res_ok = {**hood_call, "ci_rank_score": 0.30, "rejection_reason": "opposing_ci_rank_direction"}
        ok_pass = eval_option_eligibility(
            res_ok, "HOOD", cat_net=0.20, sniper_mode=True, sniper_cfg=self.live_cfg,
            opt_cal=cal_prior, predict_calibrated_option_ev=predict_calibrated_option_ev,
            research_bp=2000.0, real_liq=3000.0, eff_padding=1000.0,
            max_candidate_budget=750.0, std_candidate_budget=750.0, hard_liq_cap=1500.0,
            today_date=_d_test(2026, 12, 2), macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True},
        )
        self.assertTrue(ok_pass, f"Expected aligned HOOD call to qualify, rej={res_ok.get('rejection_reason')}")
        self.assertIs(res_ok.get("sniper_qualified"), True)
        self.assertIsNone(res_ok.get("rejection_reason"))

        # Opposing bullish ci_rank_score (+0.60) on a PUT -> BLOCKED!
        put_cand = {
            **hood_call, "type": "put", "strike": 70.0, "greeks": {"delta": -0.48, "gamma": 0.03, "theta": -0.09, "iv": 0.67},
            "ci_rank_score": 0.60, "sim_mu_eff": -0.18, "sniper_qualified": True,
        }
        ok_put = eval_option_eligibility(
            put_cand, "HOOD", cat_net=-0.20, sniper_mode=True, sniper_cfg=self.live_cfg,
            opt_cal=cal_prior, predict_calibrated_option_ev=predict_calibrated_option_ev,
            research_bp=2000.0, real_liq=3000.0, eff_padding=1000.0,
            max_candidate_budget=750.0, std_candidate_budget=750.0, hard_liq_cap=1500.0,
            today_date=_d_test(2026, 12, 2), macro_regime={"regime": "BEAR_DEFENSIVE", "is_bearish": True},
        )
        self.assertFalse(ok_put)
        self.assertIs(put_cand.get("sniper_qualified"), False)
        self.assertEqual(put_cand.get("rejection_reason"), "opposing_ci_rank_direction")

    def test_15_premarket_equity_entry_block_preserves_afterhours(self) -> None:
        """Goal upgrade #1: blocks toxic 07:00-09:30 ET premarket equity entries when premarket_equity_entries_enabled=False."""
        from unittest.mock import MagicMock, patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(json.dumps(self.live_cfg), encoding="utf-8")
            ctrl = Controller(root, broker=MagicMock(schemas={}))

            # 08:15 ET (13:15 UTC) premarket session -> returns [] immediately before feature loading
            premarket_sess = {
                "open": True, "session": "2026-12-03", "market_hours": "extended_hours",
                "is_extended": True, "observed_at": "2026-12-03T13:15:00+00:00",
            }
            with patch("trading_control.service.market_session", return_value=premarket_sess), \
                 patch.object(ctrl, "get_calibrated_parameters", side_effect=AssertionError("Must exit before entry scan in premarket")):
                out = ctrl._screen_entries_impl({"equity": 3100.0, "cash": 3100.0, "buying_power": 3100.0, "positions": {}, "orders": []})
            self.assertEqual(out, [])

    def test_16_live_config_goal_profit_max_and_loss_cut_invariants(self) -> None:
        """Verifies all empirically OOS-validated profit-maximization & loss-minimization config invariants."""
        validate_control_config(self.live_cfg, require_core_keys=True)
        self.assertIs(self.live_cfg["premarket_equity_entries_enabled"], False)
        self.assertAlmostEqual(float(self.live_cfg["equity_entry_min_r20"]), 0.02, places=4)
        self.assertAlmostEqual(float(self.live_cfg["equity_entry_min_r5"]), 0.0, places=4)
        self.assertAlmostEqual(float(self.live_cfg["sniper_min_iv"]), 0.35, places=4)
        self.assertAlmostEqual(float(self.live_cfg["sniper_catalyst_min_iv"]), 0.30, places=4)
        self.assertAlmostEqual(float(self.live_cfg["sniper_max_opposing_ci_rank_call"]), -0.35, places=4)
        self.assertAlmostEqual(float(self.live_cfg["sniper_max_opposing_ci_rank_put"]), 0.35, places=4)
        self.assertAlmostEqual(float(self.live_cfg["option_open_stabilization_minutes"]), 20.0, places=2)
        self.assertAlmostEqual(float(self.live_cfg["option_late_day_entry_cutoff_minutes"]), 10.0, places=2)
        self.assertAlmostEqual(float(self.live_cfg["option_live_max_stop_loss_pct"]), 32.0, places=2)
        self.assertAlmostEqual(float(self.live_cfg["open_flush_stop_catastrophe_loss_frac"]), 0.26, places=4)
        self.assertAlmostEqual(float(self.live_cfg["open_cooldown_stop_bypass_min_loss_frac"]), 0.20, places=4)
        self.assertAlmostEqual(float(self.live_cfg["sniper_min_pop"]), 0.380, places=4)
        # Operation Fast & Hard outer ceilings
        self.assertAlmostEqual(float(self.live_cfg["hard_cash_floor_usd"]), 0.0, places=2)
        self.assertAlmostEqual(float(self.live_cfg["hard_options_loss_ceiling"]), 0.98, places=4)
        self.assertAlmostEqual(float(self.live_cfg["hard_aggregate_risk_ceiling"]), 1.0, places=4)
        self.assertEqual(int(self.live_cfg["pdt_discretionary_tokens"]), 200)
        # Wide Step-Floor Runner (wide_step_B) live config invariants
        self.assertIs(self.live_cfg["high_score_equity_step_runner_enabled"], True)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_stop_loss_pct"]), 1.80, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_max_stop_loss_pct"]), 2.25, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_breakeven_mfe_pct"]), 1.50, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_breakeven_floor_pct"]), 0.20, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_step_runner_tier1_mfe_pct"]), 3.50, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_step_runner_tier1_floor_pct"]), 1.50, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_step_runner_tier2_mfe_pct"]), 6.50, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_step_runner_tier2_floor_pct"]), 3.50, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_step_runner_tier3_mfe_pct"]), 10.00, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_step_runner_tier3_floor_pct"]), 6.00, places=2)
        self.assertAlmostEqual(float(self.live_cfg["high_score_equity_eod_lock_window_minutes"]), 10.0, places=2)

    def test_17_wide_step_floor_runner_holds_ntsk_breakout_and_locks_tiers_to_eod(self) -> None:
        """OOS-validated Wide Step-Floor Runner regression on real Dec 3 NTSK ($33.67) trajectory:
        - Holds through +1.0% without premature breakeven strangle
        - Locks +0.20% BE at +1.5% MFE, +1.50% at +3.5%, +3.50% at +6.5%, +6.00% at +10.0%
        - Does NOT hard-cap at +2.5% target or micro-chop on sim_peak_harvest
        - Survives the 09:40 ET $34.36 pullback wick (-2.2% off $35.14) above Tier 1 floor ($34.18)
        - Locks intraday runner cleanly at 15:52 ET via daily_eod_profit_lock (10m window)."""
        from unittest.mock import MagicMock, patch
        import trading_control.service as svc_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {**self.live_cfg, "equity_unwind_mode": "disabled"}
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            broker = MagicMock()
            broker.schemas = {}
            ctrl = Controller(root, broker=broker)
            ctrl.executor = MagicMock()
            ctrl.executor.submit.return_value = {"state": "confirmed", "order_id": "ord-ntsk-runner"}
            ctrl.ledger.set("intraday_sniper_equities", {
                "NTSK": {"symbol": "NTSK", "entry_price": 33.67, "stop_price": 32.91, "target_price": 34.51},
            })

            def _step(bid_px: float, obs_ts: str, fake_action: str = "hold"):
                q = {
                    "symbol": "NTSK", "bid": bid_px, "ask": round(bid_px + 0.04, 2), "last": bid_px,
                    "observed_at": obs_ts, "received_at": obs_ts, "source": "robinhood", "synthetic": False,
                }
                ctrl.quotes = MagicMock(return_value={"NTSK": q})
                acct = {
                    "equity": 3100.0, "cash": 2700.0, "buying_power": 2700.0, "observed_at": obs_ts,
                    "positions": {"NTSK": {"symbol": "NTSK", "quantity": 12.0, "sellable": 12.0, "average_cost": 33.67, "is_intraday_sniper": True, "enable_sim_vs_reality": True}},
                    "quotes": {"NTSK": q}, "orders": [],
                }
                sess = {"open": True, "session": "2026-12-03", "market_hours": "regular_hours", "is_extended": False, "observed_at": obs_ts}
                fake_ev = {
                    "recommended_action": fake_action,
                    "reason_detail": "abtp_eq_peak_harvest(test)" if fake_action == "sim_peak_harvest" else "within_sim_cone",
                    "gittins_bps_per_hr": 20.0, "protect_from_recirc_trim": True,
                }
                orig_vq = svc_mod.validate_quote
                svc_mod.validate_quote = lambda *a, **kw: None
                try:
                    with patch("trading_control.equity_sim_tracker.evaluate_held_equity_sim_vs_reality", return_value=fake_ev):
                        props = ctrl.monitor_protection(acct, session=sess)
                finally:
                    svc_mod.validate_quote = orig_vq
                marks = ctrl.ledger.get("protection", {})
                return props, marks.get("NTSK", {})

            # 1. +1.0% ($34.01) -> no premature BE ratchet, stays on initial downside stop (< $33.67)
            p1, m1 = _step(34.01, "2026-12-03T14:35:00+00:00", fake_action="sim_peak_harvest")
            self.assertEqual(p1, [], f"Must NOT exit on +1.0% sim_peak_harvest in step-runner mode: {p1}")
            self.assertLess(float(m1["stop"]), 33.67)

            # 2. +1.6% ($34.21) -> locks +0.20% BE floor ($33.74)
            p2, m2 = _step(34.21, "2026-12-03T14:35:30+00:00")
            self.assertEqual(p2, [])
            self.assertAlmostEqual(float(m2["stop"]), round(33.67 * 1.002, 2), places=2)

            # 3. +4.37% ($35.14, past old +2.5% TP cap!) -> NO target exit, locks Tier 1 (+1.50% = $34.18)
            p3, m3 = _step(35.14, "2026-12-03T14:36:30+00:00", fake_action="sim_peak_harvest")
            self.assertEqual(p3, [], f"Must NOT hard-cap at +2.5% or peak-harvest at $35.14: {p3}")
            self.assertAlmostEqual(float(m3["stop"]), round(33.67 * 1.015, 2), places=2)

            # 4. 09:40 ET consolidation wick ($34.36) -> HOLDS above $34.18 Tier 1 floor!
            p4, m4 = _step(34.36, "2026-12-03T14:40:00+00:00")
            self.assertEqual(p4, [], f"Must survive $34.36 wick above $34.18 floor: {p4}")
            self.assertAlmostEqual(float(m4["stop"]), round(33.67 * 1.015, 2), places=2)

            # 5. +7.3% ($36.13) -> locks Tier 2 (+3.50% = $34.85)
            p5, m5 = _step(36.13, "2026-12-03T14:48:00+00:00")
            self.assertEqual(p5, [])
            self.assertAlmostEqual(float(m5["stop"]), round(33.67 * 1.035, 2), places=2)

            # 6. +10.3% ($37.14) -> locks Tier 3 (+6.00% = $35.69)
            p6, m6 = _step(37.14, "2026-12-03T14:58:00+00:00")
            self.assertEqual(p6, [])
            self.assertAlmostEqual(float(m6["stop"]), round(33.67 * 1.060, 2), places=2)

            # 7. At 15:40 ET (20m to close, outside 10m EOD window) -> still holds!
            p7, _ = _step(36.80, "2026-12-03T20:40:00+00:00")
            self.assertEqual(p7, [], f"Should still hold at 15:40 ET outside 10m EOD window: {p7}")

            # 8. At 15:52 ET (8m to close, inside 10m EOD window) -> locks runner via daily_eod_profit_lock!
            p8, _ = _step(37.03, "2026-12-03T20:52:00+00:00")
            self.assertEqual(len(p8), 1, f"Expected daily_eod_profit_lock at 15:52 ET, got {p8}")
            self.assertEqual(p8[0]["reason"], "daily_eod_profit_lock")


if __name__ == "__main__":
    unittest.main()
