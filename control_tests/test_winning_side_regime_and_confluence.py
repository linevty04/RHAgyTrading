"""Tests for Pillars 1 & 2 + Apex Super-Confluence: Regime Integrity, Counter-Regime Invalidation,
Convexity Efficiency, L2 OBI Anti-Contradiction, and Mamba-3 CI + News + OSINT + Sims Apex Boost."""

from datetime import datetime, timezone
import unittest

from trading_control.behavioral_governor import (
    compute_option_convexity_efficiency,
    evaluate_option_confluence_and_apex,
)
from trading_control.option_sim_tracker import evaluate_held_option_sim_vs_reality
from trading_control.options_worker import compute_stage1_maker_price, eval_option_eligibility


class TestWinningSideRegimeAndConfluence(unittest.TestCase):
    def test_low_iv_convexity_trap_blocks_tlt_o_xlf(self):
        # Real sniper-era low-IV losers: TLT (11% IV), O (18% IV), XLF (19% IV)
        for sym, spot, iv, delta, bid, ask in (
            ("TLT", 80.5, 0.114, -0.68, 0.90, 0.93),
            ("O", 58.0, 0.180, 0.62, 1.60, 1.70),
            ("XLF", 57.2, 0.193, 0.48, 0.96, 0.99),
        ):
            res = compute_option_convexity_efficiency(spot=spot, iv=iv, delta=delta, bid=bid, ask=ask)
            self.assertFalse(res["passed"], f"Expected {sym} (iv={iv}) to fail convexity gate")
            self.assertIn("low_iv_convexity_trap", res["reason"])

        # High-convexity trend leader passes cleanly (NKE 52% IV, tight spread)
        ok_res = compute_option_convexity_efficiency(spot=65.0, iv=0.52, delta=-0.53, bid=2.34, ask=2.40)
        self.assertTrue(ok_res["passed"])

    def test_eval_option_eligibility_enforces_convexity_and_tight_opposing_nlp(self):
        cand_xlf = {
            "symbol": "XLF",
            "type": "call",
            "spot": 57.2,
            "strike": 57.5,
            "bid": 0.96,
            "ask": 0.99,
            "spread_fraction": 0.0308,
            "dte_days": 21,
            "iv": 0.193,
            "greeks": {"delta": 0.48, "iv": 0.193},
            "gpu_mc_price": 1.05,
            "gpu_mc_pop": 0.46,
            "gpu_mc_ev": 4.0,
            "gpu_pathwise_ev": 3.0,
            "historical_replay_mean_pnl": 10.0,
            "liquidity_qualified": True,
        }
        cfg = {
            "sniper_convexity_gate_enabled": True,
            "sniper_min_iv": 0.25,
            "sniper_max_spread_to_1d_sigma": 0.35,
            "sniper_max_opposing_nlp_put": 0.15,
            "sniper_max_opposing_nlp_call": -0.15,
        }
        ok = eval_option_eligibility(cand_xlf, sym_name="XLF", cat_net=0.0, sniper_mode=True, sniper_cfg=cfg)
        self.assertFalse(ok)
        self.assertIn("low_iv_convexity_trap", str(cand_xlf.get("rejection_reason") or ""))

        # Black Friday IREN Put had positive NLP (+0.19): must now be rejected when sniper_max_opposing_nlp_put=0.15
        cand_iren = {
            "symbol": "IREN",
            "type": "put",
            "spot": 12.86,
            "strike": 15.0,
            "bid": 3.10,
            "ask": 3.20,
            "spread_fraction": 0.0317,
            "dte_days": 27,
            "iv": 1.25,
            "greeks": {"delta": -0.61, "iv": 1.25},
            "gpu_mc_price": 3.25,
            "gpu_mc_pop": 0.4625,
            "gpu_mc_ev": 5.0,
            "gpu_pathwise_ev": 3.65,
            "historical_replay_mean_pnl": 10.0,
            "liquidity_qualified": True,
        }
        ok_iren = eval_option_eligibility(cand_iren, sym_name="IREN", cat_net=0.19, sniper_mode=True, sniper_cfg=cfg)
        self.assertFalse(ok_iren)
        self.assertEqual(cand_iren.get("rejection_reason"), "opposing_catalyst_direction")

    def test_black_friday_iren_put_blocked_by_confluence_and_regime_gate(self):
        # Exact Black Friday 2026-11-27 09:50 ET IREN $15P features during BULL_EXPANSION
        res = evaluate_option_confluence_and_apex(
            symbol="IREN",
            option_type="put",
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False},
            l2_obi=0.1522,       # Bullish order book against a Put!
            fp_drift=-0.6595,
            net_nlp=0.1896,      # Bullish news against a Put!
            underlying_r1=0.012,
            gpu_mc_pop=0.4625,
            gpu_pathwise_ev=3.65,
        )
        self.assertFalse(res["passed"])
        self.assertFalse(res["is_apex_aligned"])

    def test_l2_obi_veto_preserves_extreme_catalyst_winners_like_intc_and_wulf(self):
        # INTC 11/25 +$80 win: BEAR_DEFENSIVE, strong bearish NLP (-1.4464) overrides opposing L2 (+0.1959)
        res_intc = evaluate_option_confluence_and_apex(
            symbol="INTC",
            option_type="put",
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bullish": False, "is_bearish": True},
            l2_obi=0.1959,
            fp_drift=-0.10,
            net_nlp=-1.4464,
            underlying_r1=-0.022,
            gpu_mc_pop=0.464,
            gpu_pathwise_ev=9.05,
        )
        self.assertTrue(res_intc["passed"])

        # SLV 11/25 -$73 loss: no catalyst (NLP=0.0) + bullish L2 (+0.1609) on a Put -> BLOCKED
        res_slv = evaluate_option_confluence_and_apex(
            symbol="SLV",
            option_type="put",
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bullish": False, "is_bearish": True},
            l2_obi=0.1609,
            fp_drift=0.0173,
            net_nlp=0.0,
            underlying_r1=0.004,
            gpu_mc_pop=0.4536,
            gpu_pathwise_ev=3.11,
        )
        self.assertFalse(res_slv["passed"])
        self.assertIn("l2_obi_contradiction", str(res_slv["rejection_reason"]))

    def test_apex_super_confluence_all_systems_aligned_bets_bigger_and_faster(self):
        # Mamba-3 CI + News/NLP + OSINT + GPU Sims + Regime + L2 ALL aligned bullish -> Apex Super-Confluence!
        ci_bull = {
            "ci_rank_score": 1.25,
            "rank_weight": 0.35,
            "directional_weight": 0.45,
            "calibrated_continuation_prob": 0.64,
            "analog_win_rate": 0.62,
        }
        res = evaluate_option_confluence_and_apex(
            symbol="RBLX",
            option_type="call",
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False},
            l2_obi=0.28,
            fp_drift=0.22,
            rough_hurst_h=0.62,
            net_nlp=0.85,
            osint_bias=0.22,
            osint_confidence=0.80,
            osint_risk_veto=False,
            ci_signal=ci_bull,
            underlying_r1=0.018,
            gpu_mc_pop=0.54,
            gpu_pathwise_ev=6.50,
            t0_cont_edge=3.20,
        )
        self.assertTrue(res["passed"])
        self.assertTrue(res["is_apex_aligned"])
        self.assertGreaterEqual(res["apex_size_mult"], 1.30)
        self.assertEqual(res["apex_fast_maker_peg_frac"], 0.45)
        self.assertEqual(res["apex_s1_ttl_seconds"], 15.0)
        # Verify faster Stage-1 maker peg stays strictly < ask
        std_px = compute_stage1_maker_price(1.00, 1.20, peg_frac=0.35)
        apex_px = compute_stage1_maker_price(1.00, 1.20, peg_frac=res["apex_fast_maker_peg_frac"])
        self.assertGreater(apex_px, std_px)
        self.assertLess(apex_px, 1.20)

    def test_counter_regime_invalidation_exits_black_friday_iren_at_1047_et(self):
        # Replay exact IREN $15P Black Friday 10:47 ET tick (56.8m elapsed, pnl_mid=-11.8%, spot 12.865 -> 13.365)
        anchor = {
            "entry_ts": "2026-11-27T14:50:16+00:00",
            "entry_spot": 12.865,
            "fill_price": 3.10,
            "entry_iv": 1.253,
            "entry_mu_eff": -0.05,
            "entry_nlp_score": 0.1896,
            "pre_gpu_mc_pop": 0.4625,
        }
        now_1047 = datetime(2026, 11, 27, 15, 47, 4, tzinfo=timezone.utc)
        res = evaluate_held_option_sim_vs_reality(
            contract_id="iren-15p-test",
            symbol="IREN",
            option_type="put",
            strike=15.0,
            dte_days=27.0,
            entry_premium=3.10,
            quantity=1,
            bid=2.68,
            ask=2.79,
            spot=13.365,
            iv=1.25,
            delta=-0.56,
            theta=-0.04,
            peak_mark=3.15,
            target_pnl_frac=0.35,
            stop_loss_frac=0.25,
            live_nlp_score=0.15,
            fp_drift=-0.65,
            aligned_conviction=False,
            anchor=anchor,
            now_dt=now_1047,
            macro_regime="BULL_EXPANSION",
        )
        self.assertEqual(res["recommended_action"], "sim_divergence_stop")
        self.assertIn("counter_regime_invalidation", res["reason_detail"])

    def test_pre_weekend_counter_regime_flatten_catches_dying_orphan(self):
        anchor = {
            "entry_ts": "2026-11-27T14:50:16+00:00",
            "entry_spot": 12.865,
            "fill_price": 3.10,
            "entry_iv": 1.25,
            "pre_gpu_mc_pop": 0.46,
        }
        now_1240 = datetime(2026, 11, 27, 17, 40, 0, tzinfo=timezone.utc)
        res = evaluate_held_option_sim_vs_reality(
            contract_id="iren-prewknd",
            symbol="IREN",
            option_type="put",
            strike=15.0,
            dte_days=27.0,
            entry_premium=3.10,
            quantity=1,
            bid=2.76,
            ask=2.84,
            spot=13.26,
            iv=1.25,
            delta=-0.58,
            theta=-0.04,
            peak_mark=3.12,
            target_pnl_frac=0.35,
            stop_loss_frac=0.25,
            aligned_conviction=False,
            anchor=anchor,
            now_dt=now_1240,
            macro_regime="BULL_EXPANSION",
            in_pre_weekend_audit=True,
        )
        self.assertEqual(res["recommended_action"], "sim_divergence_stop")
        self.assertIn("pre_weekend_counter_regime_flatten", res["reason_detail"])


if __name__ == "__main__":
    unittest.main()
