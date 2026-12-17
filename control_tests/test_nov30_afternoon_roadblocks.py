"""Regression tests for 2026-11-30 afternoon live-trading loss roadblocks.

Covers all 7 confirmed root causes from Monday afternoon (12:56-15:16 ET):
  1. Robinhood non-empty UUID in o['ref_id'] shadowed ledger ':maker_s1'/':maker_s2' TTLs -> 180s adverse-selection trap.
  2. Resting unfilled option buy orders now cancel early on >=0.35% adverse underlying spot move.
  3. Confluence gate hardened: headline volume alone cannot bypass L2 contradiction or CAPITAL_PRESERVATION;
     dual-negative (fp_drift < 0 & l2_obi < 0) and bottom-decile Mamba-3 rank (<= -0.60) hard-vetoed.
  4. Breeden-Litzenberger bl_pq_edge_ratio signed [-1, 1] vs ratio (> 1) LLR sign inversion fixed.
  5. Intraday option falling-knife guard (<= -12%) blocks UBER (-15.85%) & WFC (-17.21%) in both service & worker.
  6. Smooth diminishing-returns catalyst_score saturation above |1.0| (exact identity inside [-1, +1]).
  7. GPU Optional-Stopping martingale conservation (no 60/40 SL free-money arbitrage) and centered float64
     Snell Ridge regression (no +$50-$60 uncentered C* inflation on INTC/UBER).
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

try:
    import torch as _torch_mod
    _TORCH_AVAILABLE = bool(
        isinstance(getattr(_torch_mod, "__version__", None), str)
        and hasattr(_torch_mod, "Tensor")
        and hasattr(_torch_mod.device("cpu"), "type")
    )
except Exception:
    _torch_mod = None
    _TORCH_AVAILABLE = False

from trading_control.behavioral_governor import (
    compute_decorrelated_llr_confluence,
    evaluate_option_confluence_and_apex,
)
from trading_control.discovery_store import DiscoveryStore
from trading_control.option_sim_tracker import evaluate_snell_continuation_value
from trading_control.options_worker import eval_option_eligibility
from trading_control.service import Controller


class _MockCancelBroker:
    def __init__(self):
        self.calls = []
        self.schemas = {"cancel_option_order": {}, "cancel_equity_order": {}}
        self.allow_writes = True

    def call(self, tool_name, payload):
        self.calls.append((tool_name, dict(payload)))
        return {"state": "cancelled", "id": payload.get("order_id")}


class TestNov30AfternoonRoadblocks(unittest.TestCase):
    def _make_controller(self, tmp_root: Path, cfg_overrides=None):
        cfg_path = tmp_root / "trading_control" / "config.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        (tmp_root / "database").mkdir(parents=True, exist_ok=True)
        base_cfg = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "mode": "live",
            "sniper_options_calibration": True,
            "force_sniper_in_tests": True,
            "sniper_maker_s1_ttl_seconds": 15.0,
            "sniper_maker_s2_ttl_seconds": 35.0,
            "entry_order_ttl_seconds": 180.0,
            "option_resting_adverse_spot_cancel_frac": 0.0035,
            "intraday_option_exhaustion_max_chg_pct": 0.30,
            "intraday_option_exhaustion_early_max_chg_pct": 0.40,
            "intraday_option_falling_knife_min_chg_pct": -0.12,
        }
        if cfg_overrides:
            base_cfg.update(cfg_overrides)
        cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")
        broker = _MockCancelBroker()
        ctrl = Controller(tmp_root, broker=broker)
        return ctrl, broker

    def test_01_maker_ttl_resolves_ledger_ref_id_over_robinhood_uuid_and_adverse_spot_cancels(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl, broker = self._make_controller(Path(td))
            now_dt = datetime.now(timezone.utc)

            # Case A: Resting Stage-1 order is 18s old, Robinhood returns its own UUID in o['ref_id']
            # (non-empty, without ':maker_s1'). Must look up ledger intents.ref_id and cancel as maker_s1_expired!
            oid_s1 = "6b0db916-9b10-403a-90a6-d898944c7cd7"
            ledger_ref_s1 = "c553ca12-2210-5729-b932-6bcbd9dc930e:maker_s1"
            with ctrl.ledger.connect() as c_db:
                c_db.execute(
                    "INSERT INTO intents(ref_id, payload, state, broker_id, cash, risk, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        ledger_ref_s1,
                        json.dumps({"quote": {"symbol": "MARA", "option_type": "call", "s1_ref_spot": 5.85}}),
                        "submitted",
                        oid_s1,
                        154.0,
                        154.0,
                        (now_dt - timedelta(seconds=18)).isoformat(),
                        (now_dt - timedelta(seconds=18)).isoformat(),
                    ),
                )
                c_db.commit()

            # Case B: Fresh Stage-1 order (only 5s old < 15s TTL), but underlying INTC dumped -0.60% (> 0.35% threshold).
            # Must pull IMMEDIATELY as adverse_spot_cancelled before toxic flow runs over our stale bid!
            oid_adv = "6b0dbfd9-0d80-403a-90a6-d898944c9999"
            ledger_ref_adv = "6058a2a9-e6b9-5694-b023-fdab39a8eba9:maker_s1"
            with ctrl.ledger.connect() as c_db:
                c_db.execute(
                    "INSERT INTO intents(ref_id, payload, state, broker_id, cash, risk, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        ledger_ref_adv,
                        json.dumps({"quote": {"symbol": "INTC", "option_type": "call", "s1_ref_spot": 60.00}}),
                        "submitted",
                        oid_adv,
                        370.0,
                        370.0,
                        (now_dt - timedelta(seconds=5)).isoformat(),
                        (now_dt - timedelta(seconds=5)).isoformat(),
                    ),
                )
                c_db.commit()

            account = {
                "buying_power": 1500.0,
                "cash": 2000.0,
                "limited_margin": True,
                "quotes": {
                    "MARA": {"bid": 5.85, "ask": 5.86, "last": 5.855},
                    "INTC": {"bid": 59.60, "ask": 59.64, "last": 59.62},  # -0.63% adverse drop vs s1_ref_spot 60.00
                },
                "orders": [
                    {
                        "id": oid_s1,
                        "ref_id": "01a22dbd-81d6-7828-820d-0dd060e46eb8",  # Robinhood UUID shadowing bug!
                        "chain_symbol": "MARA",
                        "state": "confirmed",
                        "created_at": (now_dt - timedelta(seconds=18)).isoformat(),
                        "price": "0.77",
                        "quantity": "2",
                        "cumulative_quantity": "0",
                        "legs": [{"position_effect": "open", "side": "buy"}],
                    },
                    {
                        "id": oid_adv,
                        "ref_id": "01a22db5-6adc-7524-9e24-78d214e81591",
                        "chain_symbol": "INTC",
                        "state": "confirmed",
                        "created_at": (now_dt - timedelta(seconds=5)).isoformat(),
                        "price": "3.70",
                        "quantity": "1",
                        "cumulative_quantity": "0",
                        "legs": [{"position_effect": "open", "side": "buy"}],
                    },
                ],
            }
            cancelled = ctrl.cancel_stale_entry_orders(account)
            by_oid = {c["order_id"]: c for c in cancelled}
            self.assertIn(oid_s1, by_oid)
            self.assertEqual(by_oid[oid_s1]["stage"], "maker_s1_expired")
            self.assertIn(oid_adv, by_oid)
            self.assertEqual(by_oid[oid_adv]["stage"], "adverse_spot_cancelled")
            self.assertEqual(len(broker.calls), 2)

    def test_02_confluence_blocks_intc_l2_uber_dual_neg_mara_ci_rank_and_preserves_capital_preservation(self):
        bull_reg = {"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False}

        # Replay 1: INTC $60C (13:26 ET) — heavy opposing L2 (-0.2138) + negative fp_drift (-0.0155) + NLP +1.22
        res_intc = evaluate_option_confluence_and_apex(
            symbol="INTC",
            option_type="call",
            macro_regime=bull_reg,
            l2_obi=-0.2138,
            fp_drift=-0.0155,
            net_nlp=1.2237,
            underlying_r1=0.008,
            gpu_mc_pop=0.49,
            gpu_pathwise_ev=3.35,
        )
        self.assertFalse(res_intc["passed"])
        self.assertIn("l2_obi_contradiction", str(res_intc["rejection_reason"]))

        # Replay 2: UBER $64C (13:01 ET) — dual-negative fp_drift (-0.0478) & l2_obi (-0.0536) despite NLP +2.99
        res_uber = evaluate_option_confluence_and_apex(
            symbol="UBER",
            option_type="call",
            macro_regime=bull_reg,
            l2_obi=-0.0536,
            fp_drift=-0.0478,
            net_nlp=2.9898,
            underlying_r1=-0.005,
            gpu_mc_pop=0.49,
            gpu_pathwise_ev=3.10,
        )
        self.assertFalse(res_uber["passed"])
        self.assertIn("dual_negative_microstructure", str(res_uber["rejection_reason"]))

        # Replay 3: MARA $5.5C (13:35 ET) — bottom-decile Mamba-3 rank (-0.891) + dual negative fp & l2 despite NLP +3.75
        res_mara = evaluate_option_confluence_and_apex(
            symbol="MARA",
            option_type="call",
            macro_regime=bull_reg,
            l2_obi=-0.0712,
            fp_drift=-0.0260,
            net_nlp=3.7545,
            ci_signal={"ci_rank_score": -0.891, "rank_weight": 0.30, "directional_weight": 0.25, "calibrated_continuation_prob": 0.48},
            underlying_r1=0.010,
            gpu_mc_pop=0.49,
            gpu_pathwise_ev=1.47,
        )
        self.assertFalse(res_mara["passed"])

        # Replay 4: CAPITAL_PRESERVATION (extra_confluence_required=1 -> needs 4 aligned) must NOT be bypassed by NLP=+1.80!
        res_cap_pres = evaluate_option_confluence_and_apex(
            symbol="XYZ",
            option_type="call",
            macro_regime=bull_reg,
            l2_obi=0.01,        # neutral (0)
            fp_drift=0.005,     # neutral (0)
            net_nlp=1.80,       # aligned (+1)
            underlying_r1=0.006,# aligned (+1)
            gpu_mc_pop=0.43,    # neutral/weak
            gpu_pathwise_ev=0.5,
            min_aligned_signals=3,
            extra_confluence_required=1,
        )
        self.assertFalse(res_cap_pres["passed"])
        self.assertIn("insufficient_confluence", str(res_cap_pres["rejection_reason"]))

        # Positive control: cleanly aligned bullish breakout still passes with Apex alignment
        res_good = evaluate_option_confluence_and_apex(
            symbol="NVDA",
            option_type="call",
            macro_regime=bull_reg,
            l2_obi=0.22,
            fp_drift=0.06,
            price_hurst_dfa=0.61,
            net_nlp=0.90,
            osint_bias=0.15,
            osint_confidence=0.75,
            ci_signal={"ci_rank_score": 0.95, "rank_weight": 0.35, "directional_weight": 0.40, "calibrated_continuation_prob": 0.62, "analog_win_rate": 0.60},
            bl_pq_edge_ratio=0.22,
            snell_ev=12.0,
            gpu_mc_pop=0.53,
            gpu_pathwise_ev=6.5,
            t0_cont_edge=2.5,
            underlying_r1=0.014,
        )
        self.assertTrue(res_good["passed"])
        self.assertTrue(res_good["is_apex_aligned"])

    def test_03_bl_pq_edge_ratio_signed_and_ratio_conventions_both_correct(self):
        # Live options_worker signed excess-edge convention in [-1.0, +1.0] centered at 0.0:
        pos_signed = compute_decorrelated_llr_confluence(option_type="call", bl_pq_edge_ratio=0.18)
        neg_signed = compute_decorrelated_llr_confluence(option_type="call", bl_pq_edge_ratio=-0.35)
        zero_signed = compute_decorrelated_llr_confluence(option_type="call", bl_pq_edge_ratio=0.0)
        # Legacy ratio convention (> 1.0):
        pos_ratio = compute_decorrelated_llr_confluence(option_type="call", bl_pq_edge_ratio=1.35)

        self.assertGreater(pos_signed["channel_llrs"]["mamba3_bl_pq"], 0.40)
        self.assertLess(neg_signed["channel_llrs"]["mamba3_bl_pq"], -0.70)
        self.assertEqual(zero_signed["channel_llrs"]["mamba3_bl_pq"], 0.0)
        self.assertGreater(pos_ratio["channel_llrs"]["mamba3_bl_pq"], 0.30)

    def test_04_intraday_option_falling_knife_guard_blocks_uber_and_wfc(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl, _ = self._make_controller(Path(td))
            # UBER $64C crashing -15.85% intraday -> blocked in Controller._check_option_intraday_exhaustion
            self.assertTrue(
                ctrl._check_option_intraday_exhaustion(
                    {"option_intraday_chg_pct": -0.1585, "option_prev_close": 3.98},
                    ask_px=3.35,
                    net_nlp=2.99,
                    mins_since_open=210.0,
                )
            )
            # Mild -5% pullback is NOT a falling knife
            self.assertFalse(
                ctrl._check_option_intraday_exhaustion(
                    {"option_intraday_chg_pct": -0.05, "option_prev_close": 3.50},
                    ask_px=3.32,
                    net_nlp=0.50,
                    mins_since_open=210.0,
                )
            )

        # Also blocked in options_worker.eval_option_eligibility (WFC -17.21%)
        cand_wfc = {
            "symbol": "WFC",
            "type": "call",
            "spot": 82.0,
            "strike": 82.5,
            "bid": 2.10,
            "ask": 2.16,
            "spread_fraction": 0.028,
            "dte_days": 18,
            "iv": 0.34,
            "greeks": {"delta": 0.48, "iv": 0.34},
            "option_prev_close": 2.61,
            "option_intraday_chg_pct": -0.1721,
            "gpu_mc_price": 2.25,
            "gpu_mc_pop": 0.49,
            "gpu_mc_ev": 6.0,
            "gpu_pathwise_ev": 4.0,
            "historical_replay_mean_pnl": 10.0,
            "liquidity_qualified": True,
        }
        s_cfg = {
            "intraday_option_exhaustion_max_chg_pct": 0.30,
            "intraday_option_exhaustion_early_max_chg_pct": 0.40,
            "intraday_option_falling_knife_min_chg_pct": -0.12,
        }
        ok = eval_option_eligibility(cand_wfc, sym_name="WFC", cat_net=1.50, sniper_mode=True, sniper_cfg=s_cfg)
        self.assertFalse(ok)
        self.assertEqual(cand_wfc.get("rejection_reason"), "intraday_option_falling_knife")

    def test_05_catalyst_score_smooth_saturation_identity_below_one_capped_above(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl, _ = self._make_controller(root)
            store = DiscoveryStore(root / "database/discovery.db")
            now_iso = datetime.now(timezone.utc).isoformat()
            exp_iso = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()

            # Single article <= 1.0 stays 100% exact identity
            store.catalyst("SINGLE", "news_breakout", 1.0, 0.68, {"title": "Single clean earnings beat"}, exp_iso, key="c1", observed_at=now_iso)
            sc_single, _ = ctrl.catalyst_score("SINGLE")
            self.assertAlmostEqual(sc_single, 0.68, places=4)

            # 6 stacked positive articles summing linearly to ~4.35 saturate smoothly below 1.90
            kinds = ("llm_contract", "llm_merger", "llm_capital", "llm_earnings", "llm_approval", "llm_news")
            for idx, k in enumerate(kinds):
                store.catalyst(
                    "STACKED",
                    k,
                    0.85,
                    0.90,
                    {"article_id": f"art_{idx}", "title": f"Unique bullish headline number {idx} for STACKED"},
                    exp_iso,
                    key=f"st_{idx}",
                    observed_at=now_iso,
                )
            sc_stacked, _ = ctrl.catalyst_score("STACKED")
            self.assertGreater(sc_stacked, 1.40)
            self.assertLess(sc_stacked, 1.90)

    @unittest.skipUnless(_TORCH_AVAILABLE, "Requires PyTorch (.venv-ci)")
    def test_06_gpu_martingale_conservation_and_snell_centered_ridge(self):
        from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer

        pricer = GPUOptionsPricer()
        S0, K, T, r, iv = 100.0, 100.0, 18.0 / 365.0, 0.045, 0.40
        bs_px, _ = pricer.black_scholes_analytical(S=S0, K=K, T=T, r=r, sigma=iv, option_type="call")
        half_sp_3 = 0.015 * bs_px

        specs = [
            # 0: Zero-drift 0%-spread BS-fair martingale (Doob Optional Stopping: EV <= ~0, C* <= BS)
            {
                "contract_id": "MART_0SP",
                "symbol": "SPY",
                "spot": S0,
                "strike": K,
                "ask": bs_px,
                "bid": bs_px,
                "entry_price": bs_px,
                "iv": iv,
                "iv_eff": iv,
                "dte_years": T,
                "option_type": "call",
                "mu_eff": r,
                "lambda_eff": 0.0,
                "mu_j_eff": 0.0,
            },
            # 1: Zero-drift 3%-spread rBergomi (must be strictly negative EV!)
            {
                "contract_id": "MART_3SP",
                "symbol": "AAL",
                "spot": S0,
                "strike": K,
                "ask": bs_px + half_sp_3,
                "bid": bs_px - half_sp_3,
                "entry_price": bs_px,
                "iv": iv,
                "iv_eff": iv,
                "dte_years": T,
                "option_type": "call",
                "mu_eff": r,
                "lambda_eff": 2.0,
                "mu_j_eff": 0.0,
                "rough_vol_hurst": 0.14,
            },
            # 2: Genuine strong bullish drift (+0.45 annualized) with 3% spread -> positive Snell & POP!
            {
                "contract_id": "BULL_EDGE",
                "symbol": "NVDA",
                "spot": S0,
                "strike": K,
                "ask": bs_px + half_sp_3,
                "bid": bs_px - half_sp_3,
                "entry_price": bs_px,
                "iv": iv,
                "iv_eff": iv,
                "dte_years": T,
                "option_type": "call",
                "mu_eff": 0.45,
                "lambda_eff": 2.0,
                "mu_j_eff": 0.0,
                "rough_vol_hurst": 0.14,
            },
        ]
        _torch_mod.manual_seed(20261201)
        if _torch_mod.cuda.is_available():
            _torch_mod.cuda.manual_seed_all(20261201)
        res = pricer.price_contracts_batched(specs, paths=32_768, steps=64, risk_free_rate=r, tp_pct=0.30, sl_pct=0.25)
        mart0, mart3, bull = res[0], res[1], res[2]

        # Martingale conservation (no +$4..+$12 phantom arbitrage!)
        self.assertLessEqual(mart0["pathwise_ev_dollars"], 2.50)
        self.assertLessEqual(mart0["gpu_snell_ev"], 3.00)
        self.assertLess(mart3["pathwise_ev_dollars"], 0.0)
        self.assertLess(mart3["gpu_snell_ev"], 0.0)

        # Centered float64 Snell surface C*(t, S0, iv0) must stay tightly anchored near BS fair & decay with theta
        self.assertEqual(mart0["gpu_snell_surface"].get("method"), "centered_ridge_f64_v2")
        c_b0 = evaluate_snell_continuation_value(mart0["gpu_snell_surface"], 0.08, S0, K, iv, iv)
        c_b3 = evaluate_snell_continuation_value(mart0["gpu_snell_surface"], 0.28, S0, K, iv, iv)
        self.assertIsNotNone(c_b0)
        self.assertIsNotNone(c_b3)
        self.assertLess(c_b0, bs_px + 0.15)     # Previously blew up to $4.29!
        self.assertGreater(c_b0, bs_px - 0.35)
        self.assertLess(c_b3, c_b0)             # Previously blew up UPWARD to $5.09!

        # Genuine bullish edge remains strongly rewarded (honest executed-return POP without false gap wins)
        self.assertGreater(bull["gpu_snell_ev"], 15.0)
        self.assertGreater(bull["phys_pop"], 0.41)

        # Multi-scramble stability check across 4 independent seeds
        mart0_snell_samples = []
        for s_idx in (0, 1, 2, 3):
            _torch_mod.manual_seed(1000 + s_idx)
            if _torch_mod.cuda.is_available():
                _torch_mod.cuda.manual_seed_all(1000 + s_idx)
            r_s = pricer.price_contracts_batched(specs, paths=16_384, steps=64, risk_free_rate=r, tp_pct=0.30, sl_pct=0.25)
            mart0_snell_samples.append(float(r_s[0]["gpu_snell_ev"]))
            self.assertLess(r_s[1]["gpu_snell_ev"], 0.0)
            self.assertGreater(r_s[2]["gpu_snell_ev"], 15.0)
        mean_mart0_snell = sum(mart0_snell_samples) / len(mart0_snell_samples)
        self.assertLessEqual(abs(mean_mart0_snell), 2.50, f"Multi-scramble fair Snell mean drifted: {mart0_snell_samples}")

    def test_07_live_config_hardening_invariants(self):
        cfg = json.loads(Path("trading_control/config.json").read_text(encoding="utf-8-sig"))
        self.assertLessEqual(float(cfg["delta_corridor_aligned_multiplier"]), 1.20)
        self.assertLessEqual(float(cfg["intraday_option_falling_knife_min_chg_pct"]), -0.10)
        self.assertGreater(float(cfg["option_resting_adverse_spot_cancel_frac"]), 0.0)
        self.assertGreaterEqual(float(cfg["option_same_direction_min_spacing_seconds"]), 300.0)

    def test_08_self_healing_live_snell_time_frame_and_playbook_homogeneity(self):
        from trading_control.downtime_playbook import build_opening_gap_grid_specs
        from trading_control.option_sim_tracker import evaluate_held_option_sim_vs_reality

        # A) Fresh Day-2 live Snell surface (dte_years = 14/365) must evaluate at frac ~ 0.0 using its OWN
        # dte_years rather than stale anchor dte_at_entry=28 (which would falsely evaluate at frac=0.50!).
        fresh_surf = {
            "method": "centered_ridge_f64_v2",
            "strike": 60.0,
            "entry_iv": 0.70,
            "dte_years": 14.0 / 365.0,
            "buckets": [
                {"frac": 0.08, "coeffs": [3.50, 0.0, 0.0, 0.0]},  # t=now continuation = $3.50
                {"frac": 0.50, "coeffs": [1.80, 0.0, 0.0, 0.0]},  # mid-life continuation = $1.80
            ],
        }
        res_sn = evaluate_held_option_sim_vs_reality(
            contract_id="cid-snell-frame",
            symbol="INTC",
            option_type="call",
            strike=60.0,
            dte_days=14.0,
            entry_premium=3.70,
            quantity=1,
            bid=3.45,
            ask=3.55,
            spot=59.5,
            iv=0.70,
            delta=0.52,
            theta=-0.05,
            peak_mark=3.75,
            target_pnl_frac=0.30,
            stop_loss_frac=0.25,
            anchor={"entry_ts": "2026-11-20T15:00:00+00:00", "dte_at_entry": 28.0, "entry_iv": 0.75},
            snell_surface=fresh_surf,
        )
        self.assertAlmostEqual(float(res_sn["snell_continuation_value"]), 3.50, places=2)

        # B) Opening-gap playbook must demote non-held ci_rank_score <= -0.60 and falling-knife <= -0.12
        # behind clean aligned contracts, while keeping held contracts prioritized.
        cands = [
            {
                "contract_id": "cid-held-mara", "symbol": "MARA", "type": "call", "spot": 5.8, "strike": 5.5,
                "bid": 0.74, "ask": 0.76, "iv": 1.05, "dte_days": 24, "delta": 0.52, "is_held": True,
                "ci_rank_score": -0.95, "ci_rank_weight": 0.30, "gpu_snell_ev": 3.0,
            },
            {
                "contract_id": "cid-bad-mara", "symbol": "MARA", "type": "call", "spot": 5.8, "strike": 6.0,
                "bid": 0.55, "ask": 0.57, "iv": 1.05, "dte_days": 24, "delta": 0.46,
                "ci_rank_score": -0.95, "ci_rank_weight": 0.30, "gpu_snell_ev": 8.0,
            },
            {
                "contract_id": "cid-knife-wfc", "symbol": "WFC", "type": "call", "spot": 82.0, "strike": 82.5,
                "bid": 2.10, "ask": 2.15, "iv": 0.34, "dte_days": 18, "delta": 0.48,
                "option_intraday_chg_pct": -0.17, "gpu_snell_ev": 9.0,
            },
            {
                "contract_id": "cid-clean-nvda", "symbol": "NVDA", "type": "call", "spot": 140.0, "strike": 142.0,
                "bid": 4.10, "ask": 4.15, "iv": 0.48, "dte_days": 18, "delta": 0.47,
                "ci_rank_score": 0.85, "ci_rank_weight": 0.35, "option_intraday_chg_pct": 0.04, "gpu_snell_ev": 5.0,
            },
        ]
        specs = build_opening_gap_grid_specs(cands, gap_nodes=(0.0,), max_contracts=2, held_contract_ids={"cid-held-mara"})
        picked_cids = [s["contract_id"] for s in specs]
        self.assertEqual(picked_cids, ["cid-held-mara", "cid-clean-nvda"])

    def test_09_t2_ci_rank_veto_playbook_diversity_and_sympathy_grounding(self):
        from trading_control.downtime_llm import propagate_sympathy_readthrough
        from trading_control.downtime_playbook import build_opening_gap_grid_specs

        # A) T2 intraday_1h has rank_weight=0.0 but directional_weight > 0 (has_active_ci=True):
        #    bottom-decile ci_rank_score <= -0.60 must STILL trigger mamba3_ci_rank_contradiction!
        res_t2 = evaluate_option_confluence_and_apex(
            symbol="MARA",
            option_type="call",
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False},
            l2_obi=0.05,
            fp_drift=0.02,
            net_nlp=1.40,
            ci_signal={
                "ci_rank_score": -0.65,
                "rank_weight": 0.0,
                "directional_weight": 0.62,
                "calibrated_continuation_prob": 0.51,
            },
            underlying_r1=0.01,
            gpu_mc_pop=0.50,
            gpu_pathwise_ev=3.0,
        )
        self.assertFalse(res_t2["passed"])
        self.assertIn("mamba3_ci_rank_contradiction", str(res_t2["rejection_reason"]))

        # B) Opening-gap playbook enforces max 2 non-held strikes per symbol AND blocks T2 ci_rank <= -0.60 (ci_rw=0)
        cands = [
            {
                "contract_id": f"cid-sndk-{i}", "symbol": "SNDK", "type": "call", "spot": 95.0, "strike": 92.0 + i,
                "bid": 4.0, "ask": 4.05, "iv": 0.55, "dte_days": 18, "delta": 0.48,
                "ci_rank_score": 1.10, "ci_rank_weight": 0.0, "gpu_snell_ev": 4.0 - 0.1 * i,
            }
            for i in range(4)
        ] + [
            {
                "contract_id": "cid-mara-t2-bad", "symbol": "MARA", "type": "call", "spot": 5.8, "strike": 6.0,
                "bid": 0.55, "ask": 0.57, "iv": 1.05, "dte_days": 18, "delta": 0.46,
                "ci_rank_score": -0.65, "ci_rank_weight": 0.0, "gpu_snell_ev": 9.0,
            },
            {
                "contract_id": "cid-smci-good", "symbol": "SMCI", "type": "call", "spot": 25.0, "strike": 25.0,
                "bid": 2.10, "ask": 2.15, "iv": 0.65, "dte_days": 18, "delta": 0.50,
                "ci_rank_score": 0.72, "ci_rank_weight": 0.0, "gpu_snell_ev": 2.5,
            },
        ]
        specs = build_opening_gap_grid_specs(cands, gap_nodes=(0.0,), max_contracts=3)
        picked_syms = [s["symbol"] for s in specs]
        self.assertEqual(picked_syms.count("SNDK"), 2)
        self.assertIn("SMCI", picked_syms)
        self.assertNotIn("MARA", picked_syms)

        # C) Sympathy read-through rejects LLM ticker hallucinations (RIG="Riot", CCL="chemicals", KMI="tech")
        #    while retaining grounded peers (RIOT, FMC, BA).
        class _FakeStore:
            def universe(self, max_age_days=365):
                return [
                    {"symbol": "MARA", "name": "MARA Holdings", "payload": {"fundamentals": {"sector": "Technology Services", "industry": "Data Processing Services"}}},
                    {"symbol": "RIG", "name": "Transocean", "payload": {"fundamentals": {"sector": "Industrial Services", "industry": "Contract Drilling"}}},
                    {"symbol": "RIOT", "name": "Riot Platforms, Inc.", "payload": {"fundamentals": {"sector": "Finance", "industry": "Data Processing Services"}}},
                    {"symbol": "MTX", "name": "Minerals Technologies", "payload": {"fundamentals": {"sector": "Process Industries", "industry": "Chemicals: Specialty"}}},
                    {"symbol": "CCL", "name": "Carnival Corp Ltd.", "payload": {"fundamentals": {"sector": "Consumer Services", "industry": "Hotels/Resorts/Cruise lines"}}},
                    {"symbol": "FMC", "name": "FMC Corp", "payload": {"fundamentals": {"sector": "Process Industries", "industry": "Chemicals: Agricultural"}}},
                    {"symbol": "SNDK", "name": "SanDisk", "payload": {"fundamentals": {"sector": "Electronic Technology", "industry": "Computer Peripherals"}}},
                    {"symbol": "KMI", "name": "Kinder Morgan", "payload": {"fundamentals": {"sector": "Industrial Services", "industry": "Oil & Gas Pipelines"}}},
                ]

        dossiers = {
            "dossiers": {
                "MARA": {
                    "symbol": "MARA", "conviction": 0.75, "uncertainty": 0.15, "updated_at": datetime.now(timezone.utc).isoformat(),
                    "sympathy_peers": [
                        {"symbol": "RIG", "direction": "same", "rationale": "Riot Blockchain is also acquiring energy assets."},
                        {"symbol": "RIOT", "direction": "same", "rationale": "Riot Platforms is a direct Bitcoin mining peer."},
                    ],
                },
                "MTX": {
                    "symbol": "MTX", "conviction": 0.70, "uncertainty": 0.20, "updated_at": datetime.now(timezone.utc).isoformat(),
                    "sympathy_peers": [
                        {"symbol": "CCL", "direction": "opposite", "rationale": "CCL is a competitor in the specialty chemicals and minerals space."},
                        {"symbol": "FMC", "direction": "same", "rationale": "FMC is a specialty chemicals peer in the same sector."},
                    ],
                },
                "SNDK": {
                    "symbol": "SNDK", "conviction": 0.72, "uncertainty": 0.20, "updated_at": datetime.now(timezone.utc).isoformat(),
                    "sympathy_peers": [
                        {"symbol": "KMI", "direction": "same", "rationale": "Both companies operate in the technology sector."},
                    ],
                },
            }
        }
        res_symp = propagate_sympathy_readthrough(None, _FakeStore(), None, None, dossiers=dossiers)
        pairs = {e["pair_or_asset"] for e in (res_symp.get("edges") or [])}
        self.assertNotIn("MARA->RIG", pairs)
        self.assertNotIn("MTX->CCL", pairs)
        self.assertNotIn("SNDK->KMI", pairs)
        self.assertIn("MARA->RIOT", pairs)
        self.assertIn("MTX->FMC", pairs)


if __name__ == "__main__":
    unittest.main()
