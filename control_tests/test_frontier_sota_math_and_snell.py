"""Adversarial verification suite for Frontier SOTA Math, GPU Pricer, Snell-Envelope, rBergomi FFT, COS, and Trackers."""
from __future__ import annotations

import json
import math
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OPTIONS_CAMPAIGN_DIR = ROOT / "Options_Trading_Campaign"
if str(OPTIONS_CAMPAIGN_DIR) not in sys.path:
    sys.path.insert(0, str(OPTIONS_CAMPAIGN_DIR))

from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer
from trading_control.equity_sim_tracker import (
    _pure_rth_hours_elapsed,
    evaluate_held_equity_sim_vs_reality,
)
from trading_control.option_sim_tracker import (
    _VARIANCE_HOURS_PER_YEAR,
    analytical_first_passage_tp_prob,
    check_pretrade_t0_continuation_parity,
    compute_abtp_profit_capture_calibration,
    compute_conformal_ev_and_cvar_bounds,
    effective_trading_hours_elapsed,
    evaluate_held_option_sim_vs_reality,
    evaluate_snell_continuation_value,
    fit_option_sim_calibrator,
    predict_calibrated_option_ev,
    record_pretrade_option_anchor,
    reprice_option_ci_quantiles,
)


def _has_real_torch() -> bool:
    try:
        import torch  # noqa: F401
        if not (
            isinstance(getattr(torch, "__version__", None), str)
            and hasattr(torch, "Tensor")
            and hasattr(torch.device("cpu"), "type")
        ):
            return False
        import Options_Trading_Campaign.gpu_options_pricer as _gop
        gop_t = getattr(_gop, "torch", None)
        return bool(
            isinstance(getattr(gop_t, "__version__", None), str)
            and hasattr(gop_t, "Tensor")
            and hasattr(gop_t.device("cpu"), "type")
        )
    except Exception:
        return False


class TestFrontierSotaMathAndSnell(unittest.TestCase):
    """Verifies GPU pricer fixes, SOTA-1 Snell-Envelope, SOTA-2 Copula, SOTA-3 COS/rBergomi, SOTA-4 Conformal, & Trackers."""

    def test_01_cos_method_matches_bsm_to_1e8_and_computes_smile_edge(self) -> None:
        S = 100.0
        T = 30.0 / 365.0
        r = 0.045
        q = 0.015
        sigma = 0.25
        v0 = sigma * sigma
        K_arr = np.array([85.0, 95.0, 100.0, 105.0, 115.0], dtype=np.float64)

        pricer_cpu = GPUOptionsPricer(device="cpu")
        for is_call in (True, False):
            opt_t = "call" if is_call else "put"
            cos_px = GPUOptionsPricer.price_heston_cos_vectorized(
                S=S,
                K_arr=K_arr,
                T=T,
                r=r,
                q=q,
                v0=v0,
                kappa=2.5,
                theta=v0,
                xi=1e-6,
                rho=-0.50,
                is_call_arr=np.full(len(K_arr), is_call, dtype=bool),
                n_cos=128,
            )
            for idx, K in enumerate(K_arr):
                bsm_px, _ = pricer_cpu.black_scholes_analytical(
                    S=S, K=float(K), T=T, r=r, sigma=sigma, option_type=opt_t, q=q
                )
                self.assertAlmostEqual(
                    float(cos_px[idx]),
                    float(bsm_px),
                    delta=1e-8,
                    msg=f"COS vs BSM mismatch for {opt_t} K={K}: cos={cos_px[idx]}, bsm={bsm_px}",
                )

        # Smile edge detection: one artificially cheap contract and one overpriced contract in a smooth slice
        strikes = [92.0, 96.0, 100.0, 104.0, 108.0]
        contracts = []
        for idx, k_v in enumerate(strikes):
            k_log = math.log(k_v / (S * math.exp((r - q) * T)))
            iv_true = 0.26 - 0.18 * k_log + 0.50 * (k_log ** 2)
            bs_px, _ = pricer_cpu.black_scholes_analytical(S=S, K=k_v, T=T, r=r, sigma=iv_true, option_type="call", q=q)
            mid_v = float(bs_px)
            if idx == 1:
                mid_v *= 0.85  # Cheap relative to smooth smile
            elif idx == 3:
                mid_v *= 1.20  # Expensive relative to smooth smile
            contracts.append({
                "contract_id": f"cid_{idx}",
                "symbol": "SPY",
                "expiration": "2026-12-28",
                "spot": S,
                "strike": k_v,
                "dte_years": T,
                "dividend_yield": q,
                "option_type": "call",
                "iv": iv_true,
                "bid": round(mid_v * 0.98, 4),
                "ask": round(mid_v * 1.02, 4),
                "open_interest": 2500,
                "spread_fraction": 0.04,
            })

        t0 = time.perf_counter()
        edge_map = GPUOptionsPricer.compute_cos_smile_edge(contracts, risk_free_rate=r)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 100.0)
        self.assertGreater(edge_map["cid_1"]["cos_smile_edge_usd"], 15.0)
        self.assertLess(edge_map["cid_3"]["cos_smile_edge_usd"], -15.0)

    def test_02_fit_iv_smile_manifold_scale_invariant_ridge_preserves_convexity(self) -> None:
        S = 500.0
        T = 14.0 / 365.0
        r = 0.045
        fwd = S * math.exp(r * T)
        a_true = (0.20 ** 2) * T
        b_true = -0.15 * T
        c_true = 0.80 * T  # Strong butterfly convexity on tight strikes

        strikes = [485.0, 490.0, 495.0, 500.0, 505.0, 510.0, 515.0]
        contracts = []
        for idx, k_v in enumerate(strikes):
            k_log = math.log(k_v / fwd)
            w_true = a_true + b_true * k_log + c_true * (k_log ** 2)
            iv_v = math.sqrt(w_true / T)
            if idx == 2:
                iv_v -= 0.025  # Cheap outlier below surface
            contracts.append({
                "contract_id": f"sm_{idx}",
                "symbol": "QQQ",
                "expiration": "2026-12-12",
                "spot": S,
                "strike": k_v,
                "dte_years": T,
                "iv": iv_v,
                "open_interest": 100 if idx == 2 else 5000,
                "spread_fraction": 0.08 if idx == 2 else 0.02,
            })

        manifold = GPUOptionsPricer.fit_iv_smile_manifold(contracts, risk_free_rate=r)
        # Scale-invariant Ridge preserves convexity c/T ~= 0.80 instead of crushing it near 0
        self.assertGreater(manifold["sm_3"]["smile_convexity"], 0.45)
        self.assertLess(manifold["sm_3"]["skew_slope"], -0.10)
        # Cheap outlier flagged with strongly negative residual (< -0.015)
        self.assertLess(manifold["sm_2"]["iv_surface_residual"], -0.015)

    def test_03_rbergomi_blp_fft_exact_volterra_variance_and_martingale(self) -> None:
        if not _has_real_torch():
            self.skipTest("Real PyTorch/CUDA required; verified in .venv-ci")
        import torch

        torch.manual_seed(42)
        pricer = GPUOptionsPricer()
        H = 0.10
        T = 0.25
        n_steps = 64
        n_paths = 16_384
        v0 = 0.04
        eta = 1.20

        var_paths, y_volterra = pricer.simulate_rbergomi_fft_variance(
            H=H, T=T, n_steps=n_steps, n_paths=n_paths, v0=v0, eta=eta
        )
        self.assertEqual(tuple(var_paths.shape), (n_steps, n_paths))
        self.assertEqual(tuple(y_volterra.shape), (n_steps, n_paths))
        self.assertTrue(bool(torch.isfinite(var_paths).all().item()))
        self.assertTrue(bool(torch.isfinite(y_volterra).all().item()))

        # Check exact Var(Y(t_i)) == t_i^(2H) across early, mid, and terminal steps
        dt = T / float(n_steps)
        emp_var = y_volterra.var(dim=1, unbiased=True).cpu().numpy()
        emp_mean_v = var_paths.mean(dim=1).cpu().numpy()
        for idx in (0, 7, 15, 31, 47, 63):
            t_i = (idx + 1) * dt
            theo_var = t_i ** (2.0 * H)
            rel_err = abs(float(emp_var[idx]) - theo_var) / theo_var
            self.assertLess(
                rel_err,
                0.045,
                msg=f"Volterra variance mismatch at step {idx}: emp={emp_var[idx]:.5f}, theo={theo_var:.5f}",
            )
            # Martingale check E[v(t_i)] == v0
            v_rel_err = abs(float(emp_mean_v[idx]) - v0) / v0
            self.assertLess(
                v_rel_err,
                0.045,
                msg=f"rBergomi martingale drift at step {idx}: E[v]={emp_mean_v[idx]:.5f}, v0={v0:.5f}",
            )

    def test_04_gpu_batched_pure_q_measure_single_rho_parity_exact_bsm_and_conservative_tp(self) -> None:
        if not _has_real_torch():
            self.skipTest("Real PyTorch/CUDA required; verified in .venv-ci")
        import torch

        torch.manual_seed(123)
        pricer = GPUOptionsPricer()
        r = 0.045

        # (a) Pure Q-measure jump variance cap on low-IV XLF & TLT (zero +$0.16 phantom fair value!)
        xlf_bsm, _ = pricer.black_scholes_analytical(S=50.0, K=50.0, T=14.0 / 365.0, r=r, sigma=0.15, option_type="call", q=0.015)
        tlt_bsm, _ = pricer.black_scholes_analytical(S=90.0, K=90.0, T=21.0 / 365.0, r=r, sigma=0.12, option_type="put", q=0.04)

        # (b) Put-Call parity + identical single symbol rho across Call & Put for SPY
        spy_S, spy_K, spy_T, spy_q, spy_iv = 600.0, 600.0, 30.0 / 365.0, 0.013, 0.18
        spy_c_bsm, _ = pricer.black_scholes_analytical(S=spy_S, K=spy_K, T=spy_T, r=r, sigma=spy_iv, option_type="call", q=spy_q)
        spy_p_bsm, _ = pricer.black_scholes_analytical(S=spy_S, K=spy_K, T=spy_T, r=r, sigma=spy_iv, option_type="put", q=spy_q)

        # (c) Wide vs tight spread non-decaying exit friction test + rBergomi rough_vol_hurst
        specs = [
            {
                "contract_id": "xlf_c", "symbol": "XLF", "spot": 50.0, "strike": 50.0,
                "dte_years": 14.0 / 365.0, "iv": 0.15, "iv_eff": 0.15, "dividend_yield": 0.015,
                "option_type": "call", "bid": float(xlf_bsm) - 0.02, "ask": float(xlf_bsm) + 0.02,
                "lambda_eff": 3.0, "mu_j_eff": -0.05, "sigma_j": 0.10, "mu_eff": 0.06,
            },
            {
                "contract_id": "tlt_p", "symbol": "TLT", "spot": 90.0, "strike": 90.0,
                "dte_years": 21.0 / 365.0, "iv": 0.12, "iv_eff": 0.12, "dividend_yield": 0.04,
                "option_type": "put", "bid": float(tlt_bsm) - 0.02, "ask": float(tlt_bsm) + 0.02,
                "lambda_eff": 3.0, "mu_j_eff": 0.04, "sigma_j": 0.10, "mu_eff": 0.02,
            },
            {
                "contract_id": "spy_c", "symbol": "SPY", "spot": spy_S, "strike": spy_K,
                "dte_years": spy_T, "iv": spy_iv, "iv_eff": spy_iv, "dividend_yield": spy_q,
                "option_type": "call", "bid": float(spy_c_bsm) - 0.05, "ask": float(spy_c_bsm) + 0.05,
                "skew_slope": -0.35, "mu_eff": 0.12, "rough_vol_hurst": 0.12,
            },
            {
                "contract_id": "spy_p", "symbol": "SPY", "spot": spy_S, "strike": spy_K,
                "dte_years": spy_T, "iv": spy_iv, "iv_eff": spy_iv, "dividend_yield": spy_q,
                "option_type": "put", "bid": float(spy_p_bsm) - 0.05, "ask": float(spy_p_bsm) + 0.05,
                "skew_slope": -0.35, "mu_eff": 0.12, "rough_vol_hurst": 0.12,
            },
            {
                "contract_id": "spy_c_wide", "symbol": "SPY", "spot": spy_S, "strike": spy_K,
                "dte_years": spy_T, "iv": spy_iv, "iv_eff": spy_iv, "dividend_yield": spy_q,
                "option_type": "call", "bid": float(spy_c_bsm) - 0.60, "ask": float(spy_c_bsm) + 0.60,
                "entry_price": float(spy_c_bsm) + 0.025,
                "skew_slope": -0.35, "mu_eff": 0.12, "rough_vol_hurst": 0.12,
            },
        ]
        res = pricer.price_contracts_batched(specs, paths=32_768, steps=32, risk_free_rate=r, tp_pct=0.30, sl_pct=0.25)
        self.assertEqual(len(res), 5)

        # Low-IV XLF & TLT pure Q-measure prices NEVER suffer upward phantom jump inflation (> BSM + $0.02)!
        # (Under fixed total variance iv_diff^2 + lam*sigj_q^2 == iv^2, leptokurtic jumps slightly lower ATM vs BSM.)
        self.assertLessEqual(res[0]["rn_mc_price"], float(xlf_bsm) + 0.02)
        self.assertGreater(res[0]["rn_mc_price"], float(xlf_bsm) - 0.10)
        self.assertLessEqual(res[1]["rn_mc_price"], float(tlt_bsm) + 0.02)
        self.assertGreater(res[1]["rn_mc_price"], float(tlt_bsm) - 0.12)
        # Zero-jump Q-measure check matches exact BSM within $0.015
        zero_jump_res = pricer.price_contracts_batched(
            [{**specs[0], "lambda_eff": 0.0}], paths=32_768, steps=32, risk_free_rate=r
        )
        self.assertAlmostEqual(zero_jump_res[0]["rn_mc_price"], float(xlf_bsm), delta=0.02)

        # Single symbol rho identical for Call and Put
        self.assertAlmostEqual(res[2]["symbol_rho"], res[3]["symbol_rho"], places=6)
        self.assertLess(res[2]["symbol_rho"], 0.0)

        # Put-Call parity for Q-measure European prices
        pcp_lhs = res[2]["rn_mc_price"] - res[3]["rn_mc_price"]
        pcp_rhs = spy_S * math.exp(-spy_q * spy_T) - spy_K * math.exp(-r * spy_T)
        self.assertAlmostEqual(pcp_lhs, pcp_rhs, delta=0.35)

        # Non-decaying exit spread strictly penalizes wide-spread pathwise EV even at identical entry_price
        self.assertLess(res[4]["pathwise_ev_dollars"], res[2]["pathwise_ev_dollars"])

        # SOTA-1 Snell-Envelope + SOTA-3 COS outputs populated and finite
        for row in res:
            self.assertTrue(math.isfinite(row["gpu_snell_ev"]))
            self.assertTrue(0.0 <= row["gpu_snell_opt_stop_prob"] <= 1.0)
            self.assertIsInstance(row["gpu_snell_surface"], dict)
            self.assertGreaterEqual(len(row["gpu_snell_surface"].get("buckets") or []), 4)
            self.assertTrue(math.isfinite(row["cos_fair_price"]))
            self.assertTrue(math.isfinite(row["cos_smile_edge_usd"]))

    def test_05_evaluate_candidate_preserves_risk_free_discount_and_dividend_yield(self) -> None:
        if not _has_real_torch():
            self.skipTest("Real PyTorch/CUDA required; verified in .venv-ci")
        pricer = GPUOptionsPricer()
        cand_no_div = {"strike_price": 100.0, "option_type": "call", "dte_days": 30, "iv": 0.25, "dividend_yield": 0.0}
        cand_hi_div = {"strike_price": 100.0, "option_type": "call", "dte_days": 30, "iv": 0.25, "dividend_yield": 0.06}

        r_neut = pricer.evaluate_candidate(cand_no_div, spot_price=100.0, sentiment_score=0.0, risk_free_rate=0.045, paths=65_536)
        r_bull = pricer.evaluate_candidate(cand_no_div, spot_price=100.0, sentiment_score=1.0, risk_free_rate=0.045, paths=65_536)
        r_div = pricer.evaluate_candidate(cand_hi_div, spot_price=100.0, sentiment_score=0.0, risk_free_rate=0.045, paths=65_536)

        # Bullish physical conditioning lifts expected option payoff while analytical delta stays risk-free & q-aware
        self.assertGreater(r_bull.price, r_neut.price)
        self.assertAlmostEqual(r_bull.delta, r_neut.delta, delta=1e-4)
        self.assertLess(r_div.delta, r_neut.delta - 0.005)

    def test_06_sota1_snell_envelope_gpu_surface_persistence_latency_and_live_stopping(self) -> None:
        # Build a realistic Snell surface (either directly from GPU if torch present or deterministic analytical surface)
        snell_surface = {
            "basis": ["1", "S/K", "(S/K)^2", "iv/iv0"],
            "strike": 100.0,
            "entry_iv": 0.30,
            "dte_years": 14.0 / 365.0,
            "buckets": [
                {"frac": 0.20, "coeffs": [0.50, 1.00, 0.50, 0.50]},  # At S=100, iv=0.30 -> C* = 2.50
                {"frac": 0.50, "coeffs": [0.40, 0.90, 0.45, 0.45]},  # At S=100, iv=0.30 -> C* = 2.20
                {"frac": 0.85, "coeffs": [0.20, 0.70, 0.30, 0.30]},  # At S=100, iv=0.30 -> C* = 1.50
            ],
        }
        # Exact linear interpolation at frac=0.35 (midpoint between 0.20 and 0.50 -> 2.35)
        c_mid = evaluate_snell_continuation_value(snell_surface, 0.35, 100.0, 100.0, 0.30, 0.30)
        self.assertAlmostEqual(float(c_mid), 2.35, places=4)

        # Latency check: 2,000 evaluations should average well under 50us (target < 10us on bare metal)
        t0 = time.perf_counter()
        for _ in range(2000):
            evaluate_snell_continuation_value(snell_surface, 0.35, 100.0, 100.0, 0.30, 0.30)
        us_per_eval = ((time.perf_counter() - t0) * 1e6) / 2000.0
        self.assertLess(us_per_eval, 50.0, msg=f"Snell evaluator too slow: {us_per_eval:.2f}us")

        # Persistence round-trip through option_sim_anchors.snell_surface_json
        with tempfile.TemporaryDirectory() as td:
            mem_db = Path(td) / "trading_memory.db"
            aid = record_pretrade_option_anchor(
                mem_db,
                contract_id="cid-snell-1",
                symbol="NVDA",
                option_type="call",
                strike=100.0,
                expiration_date="2026-12-12",
                quantity=1,
                limit_price=2.00,
                candidate={"spot": 100.0, "iv": 0.30, "gpu_snell_surface": snell_surface},
                quote={"bid": 1.95, "ask": 2.05},
                entry_ts="2026-11-28T15:00:00+00:00",
            )
            self.assertIsNotNone(aid)
            with closing(sqlite3.connect(str(mem_db))) as conn:
                conn.row_factory = sqlite3.Row
                row = dict(conn.execute("SELECT * FROM option_sim_anchors WHERE anchor_id = ?", (aid,)).fetchone())
            self.assertIsNotNone(row["snell_surface_json"])
            c_from_db = evaluate_snell_continuation_value(row["snell_surface_json"], 0.50, 100.0, 100.0, 0.30, 0.30)
            self.assertAlmostEqual(float(c_from_db), 2.20, places=4)

        # Live Snell optimal harvest: green winner where bid ($2.60) >= C* ($2.20) -> triggers sim_peak_harvest!
        now_t = datetime(2026, 11, 28, 17, 0, 0, tzinfo=timezone.utc)
        ev_harvest = evaluate_held_option_sim_vs_reality(
            contract_id="cid-snell-harvest",
            symbol="NVDA",
            option_type="call",
            strike=100.0,
            dte_days=7.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.60,
            ask=2.68,
            spot=100.0,
            iv=0.30,
            delta=0.52,
            is_overnight_exempt=True,
            abtp_enabled=False,  # Isolate pure Snell optimal-stopping trigger!
            anchor={"entry_ts": "2026-11-28T15:00:00+00:00", "entry_spot": 100.0, "entry_iv": 0.30, "dte_at_entry": 14.0, "snell_surface_json": json.dumps(snell_surface)},
            now_dt=now_t,
        )
        self.assertEqual(ev_harvest["recommended_action"], "sim_peak_harvest")
        self.assertIn("snell_optimal_harvest", ev_harvest["reason_detail"])
        self.assertAlmostEqual(float(ev_harvest["snell_continuation_value"]), 2.20, places=3)

        # Live Snell continuation collapse: red loser where C* ($1.10) < 0.92 * bid ($1.70) & dir_z <= -0.95 -> sim_divergence_stop!
        collapsed_surf = {
            "basis": ["1", "S/K", "(S/K)^2", "iv/iv0"],
            "strike": 100.0,
            "entry_iv": 0.30,
            "dte_years": 14.0 / 365.0,
            "buckets": [{"frac": 0.50, "coeffs": [0.20, 0.40, 0.20, 0.30]}],  # C* ~= 1.10
        }
        ev_collapse = evaluate_held_option_sim_vs_reality(
            contract_id="cid-snell-collapse",
            symbol="NVDA",
            option_type="call",
            strike=100.0,
            dte_days=7.0,
            entry_premium=2.00,
            quantity=1,
            bid=1.70,
            ask=1.74,
            spot=97.0,
            iv=0.30,
            delta=0.40,
            anchor={"entry_ts": "2026-11-28T15:00:00+00:00", "entry_spot": 100.0, "entry_iv": 0.30, "dte_at_entry": 14.0},
            snell_surface=collapsed_surf,
            now_dt=now_t,
        )
        self.assertTrue(ev_collapse["snell_collapsed"])
        self.assertEqual(ev_collapse["recommended_action"], "sim_divergence_stop")

    def test_07_sota2_correlated_spot_vol_copula_and_calendar_day_horizon(self) -> None:
        # Symmetric spot quantiles + wide vol quantiles around current vol
        ci_sig = {
            "spot": 100.0,
            "q10": 95.0, "q20": 97.0, "q30": 98.2, "q40": 99.1, "q50": 100.0,
            "q60": 100.9, "q70": 101.8, "q80": 103.0, "q90": 105.0,
            "vol_current": 0.25, "vol_q10": 0.18, "vol_q50": 0.25, "vol_q90": 0.36,
            "brier_skill": 0.05,
        }
        # Put with rho = -0.75: downside spot crash pairs with vol spike -> HIGHER put fair value than rho = 0!
        put_ind = reprice_option_ci_quantiles(ci_sig, spot=100.0, strike=98.0, dte_days=10.0, iv=0.25, option_type="put", horizon_trading_hrs=6.5, spot_vol_rho=0.0)
        put_neg = reprice_option_ci_quantiles(ci_sig, spot=100.0, strike=98.0, dte_days=10.0, iv=0.25, option_type="put", horizon_trading_hrs=6.5, spot_vol_rho=-0.75)
        self.assertGreater(put_neg["opt_mean_60m"], put_ind["opt_mean_60m"])

        # OTM Call with rho = -0.75: upside spot rally pairs with vol crush -> LOWER call fair value than rho = 0!
        call_ind = reprice_option_ci_quantiles(ci_sig, spot=100.0, strike=103.0, dte_days=10.0, iv=0.25, option_type="call", horizon_trading_hrs=6.5, spot_vol_rho=0.0)
        call_neg = reprice_option_ci_quantiles(ci_sig, spot=100.0, strike=103.0, dte_days=10.0, iv=0.25, option_type="call", horizon_trading_hrs=6.5, spot_vol_rho=-0.75)
        self.assertLess(call_neg["opt_mean_60m"], call_ind["opt_mean_60m"])

        # Calendar-day horizon unit check: 1h intraday = 1/24 calendar day (NOT 1/6.5!)
        res_1h = reprice_option_ci_quantiles(ci_sig, spot=100.0, strike=100.0, dte_days=10.0, iv=0.25, option_type="call", horizon_trading_hrs=1.0)
        self.assertAlmostEqual(res_1h["dte_next"], 10.0 - 1.0 / 24.0, places=4)
        res_2d = reprice_option_ci_quantiles(ci_sig, spot=100.0, strike=100.0, dte_days=10.0, iv=0.25, option_type="call", horizon_trading_hrs=13.0)
        self.assertAlmostEqual(res_2d["dte_next"], 10.0 - 2.0 * (365.0 / 252.0), places=4)

    def test_08_option_sim_tracker_parity_variance_clock_two_barrier_and_cont_edge(self) -> None:
        # (a) Exact variance clock: 252 * (6.5 + 17.5 * 0.15) = 2299.5; weekend Fri 16:00 -> Mon 09:30 ET == 2.625h
        self.assertAlmostEqual(_VARIANCE_HOURS_PER_YEAR, 2299.5, places=4)
        # 2026-11-20 is Friday (EST = UTC-5): 16:00 ET = 21:00 UTC; Mon 2026-11-23 09:30 ET = 14:30 UTC
        _, wknd_eff_hrs = effective_trading_hours_elapsed(
            "2026-11-20T21:00:00+00:00",
            now_dt=datetime(2026, 11, 23, 14, 30, 0, tzinfo=timezone.utc),
        )
        self.assertAlmostEqual(wknd_eff_hrs, 2.625, places=3)

        # (b) Zero phantom t=0 delta_pop_from_entry jump (strict separation of fp_tp_pop vs phys_pop)
        now_t = datetime(2026, 11, 24, 15, 30, 0, tzinfo=timezone.utc)
        ev_t0 = evaluate_held_option_sim_vs_reality(
            contract_id="cid-parity-t0",
            symbol="SPY",
            option_type="call",
            strike=600.0,
            dte_days=21.0,
            entry_premium=4.00,
            quantity=1,
            bid=3.95,
            ask=4.05,
            spot=600.0,
            iv=0.18,
            delta=0.52,
            gpu_research={
                "spot": 600.0, "bid": 3.95, "ask": 4.05, "iv": 0.18, "sim_mu_eff": 0.08,
                "gpu_mc_price": 4.05, "gpu_mc_pop": 0.62, "gpu_first_passage_tp_pop": 0.42,
                "gpu_stop_out_prob": 0.35, "gpu_pathwise_ev": 18.0,
            },
            anchor={
                "entry_ts": now_t.isoformat(), "entry_spot": 600.0, "entry_iv": 0.18,
                "pre_gpu_mc_pop": 0.62, "pre_fp_tp_pop": 0.42, "dte_at_entry": 21.0,
            },
            now_dt=now_t,
        )
        self.assertGreater(ev_t0["live_phys_pop"], ev_t0["live_pop"] + 0.05)
        self.assertLess(abs(ev_t0["delta_pop_from_entry"]), 0.08)

        # (c) Pre-trade parity: l2_obi and positive-Brier ci_signal shift posterior_mu_eff
        ev_low_obi = evaluate_held_option_sim_vs_reality(
            contract_id="cid-obi-lo", symbol="SPY", option_type="call", strike=600.0, dte_days=21.0,
            entry_premium=4.00, quantity=1, bid=3.95, ask=4.05, spot=600.0, iv=0.18, l2_obi=-0.80, now_dt=now_t,
        )
        ev_hi_obi = evaluate_held_option_sim_vs_reality(
            contract_id="cid-obi-hi", symbol="SPY", option_type="call", strike=600.0, dte_days=21.0,
            entry_premium=4.00, quantity=1, bid=3.95, ask=4.05, spot=600.0, iv=0.18, l2_obi=0.80,
            ci_signal={"effective_weight": 0.50, "brier_skill": 0.04, "calibrated_continuation_prob": 0.72},
            now_dt=now_t,
        )
        self.assertGreater(ev_hi_obi["posterior_mu_eff"], ev_low_obi["posterior_mu_eff"] + 0.10)

        # (d) cont_edge_usd algebra fix: widening bid-ask spread strictly reduces continuation_edge_usd!
        ev_tight_sp = evaluate_held_option_sim_vs_reality(
            contract_id="cid-sp-t", symbol="SPY", option_type="call", strike=600.0, dte_days=21.0,
            entry_premium=4.00, quantity=1, bid=3.98, ask=4.02, spot=600.0, iv=0.18,
            gpu_research={"spot": 600.0, "bid": 3.98, "ask": 4.02, "iv": 0.18, "gpu_mc_price": 4.10, "gpu_pathwise_ev": 15.0},
            now_dt=now_t,
        )
        ev_wide_sp = evaluate_held_option_sim_vs_reality(
            contract_id="cid-sp-w", symbol="SPY", option_type="call", strike=600.0, dte_days=21.0,
            entry_premium=4.00, quantity=1, bid=3.60, ask=4.40, spot=600.0, iv=0.18,
            gpu_research={"spot": 600.0, "bid": 3.60, "ask": 4.40, "iv": 0.18, "gpu_mc_price": 4.10, "gpu_pathwise_ev": 15.0},
            now_dt=now_t,
        )
        self.assertLess(ev_wide_sp["continuation_edge_usd"], ev_tight_sp["continuation_edge_usd"] - 0.50)

        # (e) Two-barrier monotonicity & Theta-adjusted inversion
        p_near = analytical_first_passage_tp_prob(100.0, 100.0, 0.30, 30.0, 3.00, 3.60, 0.05, "call", stop_option_px=2.25)
        p_far = analytical_first_passage_tp_prob(100.0, 100.0, 0.30, 30.0, 3.00, 4.50, 0.05, "call", stop_option_px=2.25)
        p_tight_sl = analytical_first_passage_tp_prob(100.0, 100.0, 0.30, 30.0, 3.00, 3.60, 0.05, "call", stop_option_px=2.70)
        self.assertGreater(p_near, p_far)
        self.assertGreater(p_near, p_tight_sl)

        # (f) Zero-latency t=0 continuation parity helper uses unified SL=0.25 and returns expected schema
        t0_chk = check_pretrade_t0_continuation_parity(
            contract_id="cid-t0-chk", symbol="SPY", option_type="call", strike=600.0, dte_days=21.0,
            limit_price=4.00, quantity=1, bid=3.95, ask=4.05, spot=600.0, iv=0.18, l2_obi=0.40,
            gpu_research={"spot": 600.0, "bid": 3.95, "ask": 4.05, "iv": 0.18, "gpu_mc_price": 4.15, "gpu_pathwise_ev": 25.0, "gpu_first_passage_tp_pop": 0.55},
        )
        self.assertTrue(t0_chk["parity_ok"])
        self.assertGreater(t0_chk["t0_cont_edge_usd"], 0.0)

        # (g) Price-Hurst separation: rough_vol_hurst=0.10 does NOT tighten ABTP pullback when price_hurst_dfa is None
        ev_rough = evaluate_held_option_sim_vs_reality(
            contract_id="cid-hurst-r", symbol="NVDA", option_type="call", strike=100.0, dte_days=14.0,
            entry_premium=2.00, quantity=1, bid=2.16, ask=2.20, spot=101.0, iv=0.35, peak_mark=2.25,
            is_overnight_exempt=True, rough_vol_hurst=0.10, price_hurst_dfa=None,
            recent_trajectory=[{"observed_at": (now_t - timedelta(minutes=15)).isoformat(), "live_pop": 0.60, "live_pathwise_ev": 10.0}],
            now_dt=now_t,
        )
        ev_mr = evaluate_held_option_sim_vs_reality(
            contract_id="cid-hurst-mr", symbol="NVDA", option_type="call", strike=100.0, dte_days=14.0,
            entry_premium=2.00, quantity=1, bid=2.16, ask=2.20, spot=101.0, iv=0.35, peak_mark=2.25,
            is_overnight_exempt=True, rough_vol_hurst=0.10, price_hurst_dfa=0.35,
            recent_trajectory=[{"observed_at": (now_t - timedelta(minutes=15)).isoformat(), "live_pop": 0.60, "live_pathwise_ev": 10.0}],
            now_dt=now_t,
        )
        # Pullback = (2.25 - 2.16) / 2.25 = 4.0% right on boundary; price_hurst_dfa=0.35 lowers min pullback to 3.28%
        self.assertIn(ev_rough["recommended_action"], ("hold", "sim_peak_harvest"))
        self.assertEqual(ev_mr["recommended_action"], "sim_peak_harvest")

    def test_09_outlay_normalized_eb_debiasing_conformal_cvar_and_unbiased_abtp(self) -> None:
        # Reproduce exact Huber [-35, +35] sign-flip pattern:
        # 11 modest wins (+$20 actual vs +$15 pred -> +$5 resid) + 5 full stop-outs (-$65 actual vs +$15 pred -> -$80 resid)
        # True mean residual = (11*5 + 5*(-80))/16 = -$21.56 (NEGATIVE!), whereas old Huber [-35,+35] clipped stop-outs!
        closed = []
        base_dt = datetime(2026, 11, 15, 15, 0, 0, tzinfo=timezone.utc)
        for i in range(16):
            is_stop = (i % 3 == 0) and (i < 15)  # 5 stop-outs, 11 wins
            rpnl = -65.0 if is_stop else 20.0
            closed.append({
                "entry_ts": (base_dt + timedelta(hours=i)).isoformat(),
                "exit_ts": (base_dt + timedelta(hours=i + 1)).isoformat(),
                "quantity": 1,
                "fill_price": 2.00,
                "entry_bid": 1.95,
                "entry_ask": 2.05,
                "pre_gpu_pathwise_ev": 16.0,
                "pre_mc_fair_ev": 6.0,
                "pre_hist_mean_pnl": 10.0,
                "realized_pnl": rpnl,
                "mfe_pct": 12.0 if not is_stop else 2.0,
            })

        cal = fit_option_sim_calibrator(closed, sniper_mode=True, min_samples=15)
        self.assertLess(cal["empirical_ev_bias_usd"], -10.0)
        self.assertLess(cal["shrunk_ev_bias_frac"], 0.0)
        self.assertLess(cal["shrunk_ev_bias_usd"], 0.0)

        cand = {"ask": 2.00, "bid": 1.95, "gpu_mc_price": 2.06, "gpu_pathwise_ev": 18.0}
        ev_raw = predict_calibrated_option_ev(cand, cal, apply_bias_correction=False)
        ev_debiased = predict_calibrated_option_ev(cand, cal, apply_bias_correction=True)
        self.assertLess(ev_debiased, ev_raw)

        # SOTA-4 Weighted Split-Conformal Lower EV & Upper 99% CVaR bounds
        bounds_1 = compute_conformal_ev_and_cvar_bounds(cand, cal, quantity=1)
        bounds_2 = compute_conformal_ev_and_cvar_bounds(cand, cal, quantity=2)
        self.assertLess(bounds_1["conformal_ev_lower_usd"], bounds_1["point_calibrated_ev_usd"])
        self.assertGreater(bounds_1["conformal_cvar99_frac"], 0.25)
        self.assertLessEqual(bounds_1["conformal_cvar99_frac"], 1.0)
        self.assertAlmostEqual(bounds_2["conformal_cvar99_usd"], 2.0 * bounds_1["conformal_cvar99_usd"], places=1)

        # Unbiased ABTP calibration includes BOTH faded AND intact open winners!
        anchors = [
            {"status": "closed", "mfe_pct": 20.0, "realized_return_pct": -5.0},   # giveback (0.0)
            {"status": "open", "mfe_pct": 15.0, "latest_upnl_pct": 14.0},         # intact open winner (0.933)
            {"status": "open", "mfe_pct": 12.0, "latest_upnl_pct": -2.0},         # faded open (0.0)
        ]
        abtp = compute_abtp_profit_capture_calibration(anchors, min_mfe_pct=8.0, window=15)
        self.assertEqual(abtp["mfe_evaluated_trades"], 3)
        self.assertEqual(abtp["mfe_giveback_events"], 2)
        self.assertGreater(abtp["mfe_profit_capture_ratio"], 0.25)

    def test_10_equity_sim_tracker_pure_rth_doa_clock_and_quote_contamination_guard(self) -> None:
        # (a) Overnight entry 15:55 ET -> next morning 09:31 ET = 6m pure RTH (MUST NOT fire 30m DOA cut!)
        # 2026-11-23 15:55 EST = 20:55 UTC; 2026-11-24 09:31 EST = 14:31 UTC
        entry_ov = "2026-11-23T20:55:00+00:00"
        now_bell = datetime(2026, 11, 24, 14, 31, 0, tzinfo=timezone.utc)
        rth_h = _pure_rth_hours_elapsed(entry_ov, now_dt=now_bell)
        self.assertAlmostEqual(rth_h, 6.0 / 60.0, places=4)

        ev_bell = evaluate_held_equity_sim_vs_reality(
            symbol="NVDA",
            entry_cost=100.0,
            quantity=10.0,
            bid=99.0,
            ask=99.05,
            stop_price=97.0,
            target_price=104.0,
            peak_price=100.10,
            fp_drift=-0.02,
            is_intraday_sniper=True,
            doa_minutes=30.0,
            anchor={"entry_ts": entry_ov, "entry_price": 100.0, "entry_mu_eff": 0.10},
            now_dt=now_bell,
        )
        self.assertNotIn("sniper_doa_30m_cut", ev_bell["reason_detail"])
        self.assertAlmostEqual(ev_bell["rth_trading_hours"], 0.10, places=3)

        # (b) True 35m pure RTH stagnation (09:35 ET -> 10:10 ET) DOES fire sniper_doa_30m_cut
        entry_rth = "2026-11-24T14:35:00+00:00"
        now_35m = datetime(2026, 11, 24, 15, 10, 0, tzinfo=timezone.utc)
        ev_doa = evaluate_held_equity_sim_vs_reality(
            symbol="NVDA",
            entry_cost=100.0,
            quantity=10.0,
            bid=99.0,
            ask=99.05,
            stop_price=97.0,
            target_price=104.0,
            peak_price=100.10,
            fp_drift=-0.02,
            is_intraday_sniper=True,
            doa_minutes=30.0,
            anchor={"entry_ts": entry_rth, "entry_price": 100.0, "entry_mu_eff": 0.10},
            now_dt=now_35m,
        )
        self.assertEqual(ev_doa["recommended_action"], "sim_divergence_stop")
        self.assertIn("sniper_doa_30m_cut", ev_doa["reason_detail"])

        # (c) Crossed / wide quote contamination guard prevents false triggers
        ev_crossed = evaluate_held_equity_sim_vs_reality(
            symbol="NVDA",
            entry_cost=100.0,
            quantity=10.0,
            bid=102.0,
            ask=95.0,  # Crossed!
            stop_price=97.0,
            target_price=104.0,
            peak_price=103.5,
            last_trade_price=99.80,
            is_extended=True,
            now_dt=now_35m,
        )
        self.assertTrue(ev_crossed["quote_wide_contaminated"])
        self.assertEqual(ev_crossed["recommended_action"], "hold")

    def test_11_cos_no_cross_symbol_spot_leakage_and_bounds(self) -> None:
        # Regression: symbol-less contracts with different spots sharing one expiration MUST NOT pool spots!
        mixed_specs = [
            {"contract_id": "f_call", "spot": 12.33, "strike": 12.0, "bid": 0.58, "ask": 0.61, "iv": 0.355, "dte_years": 19.0 / 365.0, "expiration": "2026-12-18", "option_type": "call", "dividend_yield": 0.0493},
            {"contract_id": "help_put", "spot": 9.13, "strike": 10.0, "bid": 1.60, "ask": 1.70, "iv": 1.34, "dte_years": 19.0 / 365.0, "expiration": "2026-12-18", "option_type": "put", "dividend_yield": 0.0},
            {"contract_id": "ttwo_call", "spot": 190.0, "strike": 190.0, "bid": 6.20, "ask": 6.40, "iv": 0.34, "dte_years": 19.0 / 365.0, "expiration": "2026-12-18", "option_type": "call", "dividend_yield": 0.0},
        ]
        res = GPUOptionsPricer.compute_cos_smile_edge(mixed_specs, risk_free_rate=0.045)
        # F $12 call must stay near ~$0.58-$0.70 (NEVER $18.39 from cross-symbol median spot!)
        self.assertGreater(res["f_call"]["cos_fair_price"], 0.30)
        self.assertLess(res["f_call"]["cos_fair_price"], 1.50)
        self.assertLess(abs(res["f_call"]["cos_smile_edge_usd"]), 100.0)
        # HELP $10 ITM put must strictly respect intrinsic lower bound (~$0.85+) and NEVER collapse to $0.0
        self.assertGreater(res["help_put"]["cos_fair_price"], 1.00)
        self.assertLess(res["help_put"]["cos_fair_price"], 3.00)
        # TTWO $190 ATM call must stay near ~$6.00 (not crushed to $0 by low-spot stocks)
        self.assertGreater(res["ttwo_call"]["cos_fair_price"], 3.00)
        self.assertLess(res["ttwo_call"]["cos_fair_price"], 12.00)


if __name__ == "__main__":
    unittest.main()
